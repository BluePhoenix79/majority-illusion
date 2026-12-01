# Changes since the July manuscript

Everything below is relative to the manuscript and repository as they stood in
July 2026 (the NSRI-formatted `Majority_Illusion` draft and commit `68f2344`).

The short version: the manuscript was ported to the AAAI-27 author kit for the
**FrontierIR @ AAAI 2027** workshop, two analyses were added that the paper
previously lacked, and the figures were regenerated so their type is legible at
print size. Three substantive claims changed as a result. **No experiment was
re-run and no new API calls were made** — every new number comes from the
existing `results/conditions_final_standard_salvaged.csv`.

---

## 1. Target venue

| | |
|---|---|
| Venue | Workshop on New Frontiers in Information Retrieval (FrontierIR) @ AAAI 2027 |
| Deadline | **10 December 2026 (AoE)** |
| Notification | 6 January 2027 |
| Workshop | 22 or 23 February 2027, Montréal |
| Submission | OpenReview, `AAAI.org/2027/Workshop/FrontierIR` |
| Review | Double-blind, at least three reviews |
| Length | Full paper **4–7 pages**, excluding references and appendices |
| Archival | Non-archival; hosted on the workshop site |

The AAAI 2026 edition of this workshop closed on 13 November 2025. The 2027
edition changed from single-blind to **double-blind**, which is why the
manuscript is now anonymous.

---

## 2. Three claims that changed

These are the differences a co-author needs to read before signing off.

1. **The elicitation crossover is not uniform across models.** The July draft
   said the effect was "greatest in Gemini, tie-specific in DeepSeek, and mild
   in Claude." Tested properly, it is large for Gemini (−40.9 pp, *p* = 0.0001)
   and DeepSeek (−30.7 pp, *p* = 0.0085), and for **Claude it is not
   distinguishable from zero** (−8.5 pp, *p* = 0.44). The paper now says two of
   three models, not three.

2. **The majority effect is not a context-length artifact.** New analysis,
   previously absent. Holding document count fixed, majority selection still
   rises 25.1% → 97.3% → 100% at four documents (+74.9 pp, 95% CI
   [+68.1, +81.3]) and 80.0% → 99.6% at five (+19.6 pp, [+14.2, +25.3]),
   monotone for every model.

3. **Domain sensitivity is reported.** The dataset has always contrasted
   banking with general-corporate entities, and the July manuscript never said
   what happened. It did nothing: 77.6% vs 76.6% majority selection (+1.1 pp,
   CI [−4.1, +6.1]) and 5.4% vs 6.8% flagging (−1.4 pp, [−4.7, +1.9]).

---

## 3. New analysis

Both scripts avoid fitting a model, so neither can be defeated by the
separation that stopped the GEE models.

### `analysis/rq3_interaction_test.py`

Tests whether the elicitation effect genuinely reverses sign with the evidence
ratio. The July draft asserted the crossover but had no test behind it: the
intended clustered GEE interaction models hit complete or quasi-complete
separation (several cells sit at 0% or 100%) and returned no interpretable
coefficient.

Writing `D(r)` for the structured minus answer-only rate at ratio `r`, the
crossover contrast is `C = D(2:2) − ½[D(3:2) + D(2:1)]`. Its null distribution
comes from 10,000 permutations of the arm label, relabelled **at the entity
level within attribute strata** so the permutation reproduces how arms were
actually allocated and keeps each entity's conditions together. Intervals come
from 10,000 cluster-bootstrap resamples of entities in the same strata. Holm
correction across the four outcomes.

Result: significant for all four outcomes at Holm-adjusted *p* = 0.0004.
`C` = −27.0 pp for majority selection [−38.1, −16.4], +42.0 pp for flagging
[+35.8, +48.3], −14.4 pp for compromise [−20.0, −8.5], +27.6 pp for either
cautious response [+19.5, +35.6].

Writes `results/analysis_final_standard_salvaged/rq3_interaction_test.csv`.

### `analysis/rq1_document_count_control.py`

Evidence ratio and document count are not orthogonal — by increasing majority
share the context holds 4, 5, 3, 4, 5 and 4 documents — so two things change
between adjacent points on the majority curve. This script compares only within
the strips that share a count (2:2/3:1/4:0 at four documents, 3:2/4:1 at five),
with cluster-bootstrap intervals over entities. It aborts if a ratio is ever
built from more than one count.

Writes `results/analysis_final_standard_salvaged/rq1_document_count_control.csv`.

### `analysis/tests/test_rq3_interaction_test.py`

Nine tests: the vectorised entity table is checked against a direct groupby, a
planted crossover must be detected, a null dataset must not produce a
significant result, permutation must preserve arm counts within strata, the
bootstrap interval must bracket the point estimate, and Holm is checked against
a worked example.

One of these caught a real trap. The planted-crossover test initially failed
with *p* = 1.0, because the fixture gave every attribute stratum a single arm —
and permuting inside a single-armed stratum cannot change anything, so no
effect is ever detectable. The fixture was fixed, and
`check_strata_have_both_arms()` now warns if the condition ever arises in real
data. It does not fire on the current dataset: every attribute contains both
arms.

---

## 4. Manuscript: format

Ported from `\documentclass{article}` with a bespoke NSRI header to the
official AAAI-27 author kit (`paper/aaai2027.sty`, `paper/aaai2027.bst`, both
unmodified).

**Removed as forbidden by the AAAI style** — the July preamble used eight
packages and commands the style bans, one of which would not have compiled at
all:

| Removed | Why |
|---|---|
| `hyperref` + `\href` + `\hypersetup` | `aaai2027.sty` raises a hard `\PackageError`. The July source could not have compiled against AAAI style. |
| `geometry` + `\geometry{margin=1in}` | "will result in your final paper being returned to you for correction" |
| `titlesec` + `\titlespacing*` | "Commands that alter the space between sections are forbidden" |
| `float` + every `[H]` placement | on the disallowed list |
| `fancyhdr` + `\pagestyle` + NSRI header | "no page numbers, footers, or headers" |
| `\linespread{0.975}` | "Your paper will not be published if you use this command" |
| `\textfloatsep`/`\floatsep`/`\intextsep` changes | alters float spacing |
| `inputenc`, `enumitem`'s `\setlist` | superfluous / alters spacing |
| `minipage` figure grouping, `\captionsetup{font=small}` | "Do not use minipage to group figures"; captions must be 10pt roman |

**Other format work:**

- Two-column AAAI layout, `[submission]` option for double-blind, section
  numbers off (`secnumdepth 0`).
- The author kit's own listing recipe uses `\floatstyle`/`\newfloat`/
  `\floatname`, which come from the forbidden `float` package — the kit only
  gets away with it because `\usepackage{algorithm}` loads `float` behind the
  scenes. Replaced with `newfloat`'s `\DeclareFloatingEnvironment`.
- The prompt listing was 6.5in tall in a 9in column, taller than
  `\topfraction` allows, so LaTeX could never place it and deferred it to the
  end of the document. It now lives in an appendix, which the CFP excludes from
  the page count.
- Bibliography converted from a hand-written numeric Vancouver
  `thebibliography` to BibTeX with `aaai2027.bst` (author-year). `\citet` used
  where a citation is a sentence subject.
- `newcombe1998` added — Newcombe intervals were used throughout RQ3 and never
  cited.

**Build:** 8 pages, body ending on page 7, references on page 8, appendix
after. Zero overfull boxes, no undefined references or citations.

---

## 5. Manuscript: anonymisation

Double-blind review requires all of this, and all of it has been verified
against the compiled PDF's extracted text (zero hits for any author surname,
the school, the city, NSRI, github, or a bare `@`):

- Authors → "Anonymous submission"; affiliations empty.
- Removed: the Bridgeland High School / Cypress, Texas affiliation, the NSRI
  running header, the Authors' Contributions section, and the GitHub URL in the
  appendix.
- A `\begin{links}` block sits commented out in `main.tex` with a placeholder.
  **If you want to link code, publish an anonymised mirror** (e.g.
  anonymous.4open.science) — the real repository URL de-anonymises all four
  authors.
- PDF metadata carries no author or title fields, only pdfTeX's producer
  string. The creation timestamp retains a `-06'00'` timezone; the author kit
  asks for a metadata scrub, which has **not** been done.

---

## 6. Manuscript: content

**Sections removed.** AAAI permits only *Ethical Statement* and
*Acknowledgments* after the main content; the journal-style back matter is not
an AAAI convention and was consuming most of a page. Removed: Abbreviations,
Funding, Conflicts of Interest, Data Availability, AI Use Statement, Authors'
Contributions, and the appendix GitHub link. **These come back at
camera-ready** — Funding and Conflicts of Interest belong in an
`Acknowledgments` section, unnumbered and three sentences maximum, immediately
before the references.

The ethics text was kept and renamed to *Ethical Statement*, absorbing the
AI-use disclosure so that disclosure is not lost.

**Abstract** trimmed from 244 to 207 words. Every finding is retained. One
clause changed meaning: "rather than considering document repetitions or lack
of calibration of the model's confidence scores as independent pieces of
evidence" did not parse — it inverted the intended warning — and now reads
"rather than treating repeated documents as independent evidence or
self-reported confidence as a calibrated safety signal." **Worth confirming
this matches your intent.**

**Redundancy cut** (~270 words, plus later compressions). The largest items: a
Discussion subsection ("Double-Edge Effect of Confidence Elicitation") that
restated the RQ3 results; a second Discussion subsection that repeated its own
Results subsubsection nearly sentence for sentence; the claim that structured
elicitation "is a behavioral modifier rather than a passive measure" stated
twice in consecutive sentences; three separate restatements of the
modal-collapse unit of analysis; and filler such as "This further spotlights
how unique each model is."

**Compressed, losing no content**, to pay for the new material under the page
limit: the model-configuration bullets, the six-bullet ratio list, the three
bookkeeping rubric buckets, the Results opener, the Limitations opener, the
fast-tier models paragraph, the set-theoretic formalisation, and the
Introduction's majority-illusion paragraph.

**Errors fixed:**

- `comparison.png` does not exist in the repository; the figure is
  `fig5_agreement.png`. Would have been a missing-file error.
- `fig6_rq4_treat_effect.png` → `fig6_rq3_treatment_effect.png`, same.
- `fig:rq4` → `fig:rq3` (an RQ4 leftover from when there were four RQs).
- A stray duplicate `\label{doubleedged}` mid-paragraph.
- "the differences noted in 4.6" — meaningless with section numbers off; now
  names the finding.
- Figures 3 and 5 were never referenced in the text.
- Typo: "create thze prompt context".

**Added:**

- The RQ3 interaction test and the RQ1 document-count control (§2, §3).
- Domain sensitivity results.
- Exact API model identifiers (`gemini-3.5-flash`,
  `anthropic/claude-haiku-4.5`, `deepseek/deepseek-v4-flash`) and the
  collection window (2026-07-17 22:06 to 2026-07-18 05:37 UTC), taken from
  `returned_model_ids` and `timestamp_utc`.
- An RQ2 sentence conceding that minority placement was an uncontrolled
  consequence of the shuffle, so the analysis is observational.
- A Limitations sentence noting that the permutation test treats the arm label
  as exchangeable within a stratum, while assignment was deterministic.

**Figures 3 and 5 are commented out, not deleted**, for the page limit. Their
findings remain in the text and the files remain in `paper/figures/`; restoring
either is one uncomment away, but the body is already at seven pages.

---

## 7. Figures

The July figures were generated at 300 dpi on canvases 6.3–13.7 inches wide and
then scaled into a 3.3in column or 7.0in text block by LaTeX — a reduction of
2–3×, which put 10pt axis labels at roughly **4pt**. AAAI requires in-figure
text to be at least 9pt as printed.

`visualizations/common.py` gained a `PAPER_FIGS=1` mode that sizes the canvas
to its final width (3.3in or 7.0in), holds every text element at 9.5pt (9pt
floor plus headroom for `bbox_inches="tight"`), raises output to 600 dpi, and
drops in-figure titles the captions already carry. Figures are then included at
1:1. Effective type is now 9.2–9.5pt.

**Default behaviour is unchanged.** Without the environment variable the
scripts produce byte-identical canvas dimensions to before (verified:
1894×1396 px for `fig1`), and `visualizations/figures/` still holds the
screen-rendered versions. Paper figures are written to `paper/figures/`.

Three layout bugs surfaced while checking each figure at the smaller size:
Figure 4's in-bar percentages were clipped to "00%" and "0%" (now rotated 90°
and drawn only on segments ≥14%); Figure 6's two row y-labels overlapped into
unreadable overprint (now one `supylabel`); Figure 8's gap annotation sat
outside the axes and widened the bounding box past the column (now the arrow
stays, the label moved to the caption). Three identical x-labels per figure
were reduced to one.

---

## 8. Repository

- **New:** `paper/` (manuscript, bibliography, author-kit style files, six
  paper-sized figures, and a README with the build command and a
  pre-submission checklist), two analysis scripts, one test module, two result
  CSVs.
- **Modified:** `visualizations/common.py` and six plot scripts;
  `analysis/README.md`; `.gitignore` (LaTeX build artefacts, WSL
  `*:Zone.Identifier` files, and the generated `Results_and_Discussion.pdf`).
- **Git history:** a teammate force-pushed `main` in July after scrubbing a
  committed `.env` from every revision, so local `main` was reset onto the
  rewritten history. The pre-rewrite history is preserved on the local branch
  `main-prerewrite-backup`. Scrubbing history does not un-leak a credential —
  **if those keys were ever pushed publicly, rotate them.**

---

## 9. Still outstanding

1. **Nobody has read the manuscript end to end.** The Methods statistics
   paragraph, three Discussion subsections, the abstract and two Results
   paragraphs were rewritten. This is the one item not to skip.
2. **Co-author sign-off** on the removed back matter and the two commented-out
   figures.
3. **Scrub the PDF metadata** before submitting.
4. **Check the four figures in grayscale** — AAAI requires the paper to be
   decipherable without colour.
5. **Decide on an anonymised code link** for the `\begin{links}` block.
6. The paper is at the page limit with **no slack left**; the easy lossless
   trims are spent. Anything added means something else comes out.

Two design limitations remain, both acknowledged in the text and neither
fixable without new runs: the 3:2 → 2:1 step changes document count as well as
ratio, so the dip there cannot be attributed to share alone (the strips in §3
cover the overall trend but not that step); and RQ3's arms use different
entities, so arm differences are entangled with entity differences. The second
threatens a main effect more than it threatens the crossover, since entity
composition would have to interact with ratio to fake a sign reversal.
