# Paper source — FrontierIR @ AAAI 2027 submission

Anonymous submission built on the official AAAI-27 author kit.

| | |
|---|---|
| Venue | Workshop on New Frontiers in Information Retrieval (FrontierIR) @ AAAI 2027 |
| Deadline | **December 10, 2026 (AoE)** |
| Notification | January 6, 2027 |
| Workshop | February 22 or 23, 2027, Montréal |
| Submission | OpenReview, `AAAI.org/2027/Workshop/FrontierIR` |
| Review | **Double-blind**, at least three reviews |
| Length | Full paper **4–7 pages**, excluding references and appendices |
| Archival | Non-archival; hosted on the workshop website |

## Files

- `main.tex` — the manuscript (anonymous submission form)
- `refs.bib` — bibliography, BibTeX, for `aaai2027.bst`
- `aaai2027.sty`, `aaai2027.bst` — unmodified, from the AAAI-27 author kit
- `figures/` — six generated figures; four are live in the manuscript
  (`fig3_confidence_distribution.png` and `fig5_agreement.png` are commented
  out for the page limit and can be restored from `main.tex`)

## Build

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

TeX Live is installed under `~/.TinyTeX` (no root). If `pdflatex` is not on
`PATH`:

```bash
export PATH="$HOME/.TinyTeX/bin/x86_64-linux:$PATH"
```

Current build: **8 pages total**, zero overfull boxes, no undefined references
or citations. The body ends on page 7, inside the 4–7 page limit; the
references start on page 7 and the appendix runs onto page 8, and neither
counts toward the limit.

## Figures

The figures are generated at the physical size they occupy in the layout, by
`PAPER_FIGS=1`, and are included at 1:1 (or within 3% of it). Do not rescale
them in `\includegraphics` — that is what pushed the in-figure type to ~4pt in
the first draft. To regenerate:

```bash
PAPER_FIGS=1 python3 visualizations/plot_majority_curve.py --csv results/conditions_final_standard_salvaged.csv --arm all
```

Then copy the PNG from `visualizations/figures/` into `paper/figures/`. The
same pattern applies to `plot_outcome_breakdown.py` (`--arm all`),
`plot_awareness_gap.py` (`--arm distribution`), `plot_agreement.py`
(`--arm distribution`), and `plot_rq4_treatment_effect.py` (`--arm all
--output figures/fig6_rq3_treatment_effect.png`).

`PAPER_FIGS=1` sets every text element to 9.5pt (AAAI's floor is 9pt, with
headroom for `bbox_inches="tight"`), drops in-figure titles that the captions
already carry, and sizes the canvas to 3.3in (one column) or 7.0in (two).
Without it the scripts behave exactly as before.

`fig3_confidence_distribution.png` is the exception: its tight bounding box
comes out at 8.12in, so scaling it to `\textwidth` would land its type at
8.2pt. It is currently commented out of the manuscript; fix its legend width
before restoring it.

## Statistics backing RQ3

The crossover claim is tested by `analysis/rq3_interaction_test.py`
(permutation + cluster bootstrap, 10,000 draws each), not by the per-cell
Newcombe intervals alone. Numbers quoted in the Results come from
`results/analysis_final_standard_salvaged/rq3_interaction_test.csv`; re-run
that script if the condition CSV ever changes.

The document-count control quoted in RQ1 comes from
`analysis/rq1_document_count_control.py`
(`results/analysis_final_standard_salvaged/rq1_document_count_control.csv`).

## Before submitting

1. **Re-check the page count after any edit.** The body must stay within 4–7
   pages, references and appendices excluded. It currently ends on page 7,
   with no slack. References may drop to `\small` (9pt) if you go over — that
   is the only font reduction AAAI permits.
2. **Fix `\begin{links}`.** It is commented out in `main.tex` with a
   placeholder. The real repository URL de-anonymizes the authors, so publish
   an anonymized mirror (e.g. anonymous.4open.science) and link that, or leave
   the block out entirely.
3. **Scrub the PDF metadata** with a metadata-cleaning tool; the author kit
   requires it for anonymous submissions.
4. **Check the LaTeX log for overfull boxes.** AAAI: "You must fix any overflow
   into the margin (that means no overfull boxes in LaTeX)."
5. **Check the figures in grayscale.** AAAI requires the paper be decipherable
   without color, at a contrast ratio above 4.5:1.
6. For the camera-ready, swap `\usepackage[submission]{aaai2027}` for
   `\usepackage{aaai2027}`, restore the author and affiliation block, and add
   back Funding / Conflicts of Interest as an `Acknowledgments` section
   (unnumbered, three sentences maximum, immediately before the references).

## What changed from the previous (NSRI) template

Removed as forbidden by `aaai2027.sty`: `geometry`, `fancyhdr`, `titlesec`,
`float` (and every `[H]` placement), `hyperref` (a hard compile error inside
the style file), `inputenc`, `enumitem`'s `\setlist`, `\linespread{0.975}`, the
`\textfloatsep`/`\floatsep`/`\intextsep` changes, the NSRI running header, and
the `minipage` figure grouping in the awareness-gap figure.

Other changes:

- Numeric Vancouver bibliography → BibTeX with `aaai2027.bst` (author-year).
  `\cite` is remapped to `\citep` by the style file; `\citet` is used where a
  citation is the subject of a sentence.
- Journal back matter (Abbreviations, Funding, Conflicts of Interest, Data
  Availability, AI Use Statement, Authors' Contributions, Appendix) removed —
  AAAI permits only *Ethical Statement* and *Acknowledgments*. The ethics and
  AI-use text was folded into `Ethical Statement`.
- Section numbers off (`secnumdepth 0`), so the dangling "noted in 4.6"
  cross-reference in Limitations now names the finding instead.
- Figures regenerated at AAAI widths with >=9.5pt type (`PAPER_FIGS=1` in
  `visualizations/common.py`), instead of large canvases scaled down 2-3x by
  LaTeX. Figures 3 and 5 are commented out of the manuscript for the page
  limit, with their findings kept in the text, and the prompt listing moved to
  an appendix, which the CFP excludes from the count.
- Figure filenames corrected: `comparison.png` → `fig5_agreement.png`,
  `fig6_rq4_treat_effect.png` → `fig6_rq3_treatment_effect.png` (the files that
  actually exist in `visualizations/figures/`).
- `fig:rq4` → `fig:rq3`; duplicate `\label{doubleedged}` removed; Figures 3 and
  5 are now cited in the text; "create thze prompt context" typo fixed.
- Added a sentence to RQ2 conceding that minority placement was an uncontrolled
  consequence of the shuffle, so the analysis is observational.
- Added `newcombe1998` to the bibliography — the Newcombe intervals were used
  but uncited.
