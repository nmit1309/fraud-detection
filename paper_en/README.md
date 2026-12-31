# English paper (PoPETs 2027 template)

`main.tex` is the entry point. The class files (`acmart.cls`, `popets.sty`, `ACM-Reference-Format.bst`) are copied unmodified from the [2027 template](https://petsymposium.org/files/submission-template-2027.zip). The main body is 9 pages; the limit is 12.

## Compile

- **Overleaf:** New Project > Upload Project, choose a zip of this folder, compiler pdfLaTeX, main document `main.tex`.
- **Local:** `tectonic main.tex`, or `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`.

## Versions

| Version | How to get it | What to upload |
|---|---|---|
| Double-blind submission to PoPETs | compile `main.tex` as it is | only the PDF; the source contains the names |
| arXiv, with author names | `python scripts/build_arxiv.py` writes `build/arxiv-source.zip`; `main-authors.pdf` is this version compiled on Overleaf | the zip; arXiv compiles it |

Edit only `main.tex` and `sections/`. The arXiv version is always built from them, with comments removed, because arXiv publishes the source. The script stops while a red note is left; `--draft` builds anyway, for proofreading. arXiv runs BibTeX itself, so a `.bbl` file is optional; if you add one, call it `main.bbl`.

## Before submission

Rules checked on 30 December 2026 on the PETS 2027 [author page](https://www.petsymposium.org/authors-2027.php) and [call for papers](https://petsymposium.org/cfp27.php).

1. All authors read the ethics and AI statements in `sections/z-mandatory.tex` and confirm that they are true. PETS requires both. They were filled in on 30 December 2026 from the group's answers.
2. After any edit, rebuild `main.pdf` and check that it has no `[AUTHORS: ...]` note, shows "Anonymous Author(s)", and has a main body of at most 12 pages.
3. A code link is optional at submission; the release plan in the Open Science section is enough. If you add a link, use an anonymised copy (anonymous.4open.science), not the GitHub, HuggingFace or website address.
4. Issue 4, the last one for PETS 2027, closes on 28 February 2027, 23:59 Anywhere on Earth.
5. PETS allows preprints but discourages posting them during review, because reviewers may find the authors' names. Decide as a group whether to post on arXiv before or after the decision (1 May 2027 for Issue 4).
6. For arXiv, a first-time author may need an endorsement for the category. The package was compiled with Tectonic (XeTeX), not with arXiv's own pdfLaTeX, so read the PDF that arXiv builds before confirming.

## Tables and figures

Do not edit `tables/` or `figures/` by hand. `python scripts/export_paper_en.py` rebuilds them from `results/` (run `scripts/export_tables.py` first if results changed). `tests/test_paper_en.py` checks tables, references and numbers.
