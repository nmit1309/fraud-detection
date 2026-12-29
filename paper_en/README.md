# English paper (PoPETs 2027 template)

`main.tex` is the entry point. The class files (`acmart.cls`, `popets.sty`, `ACM-Reference-Format.bst`) are copied unmodified from the [2027 template](https://petsymposium.org/files/submission-template-2027.zip). The main body is 9 pages; the limit is 12.

## Compile

- **Overleaf:** New Project > Upload Project, choose a zip of this folder, compiler pdfLaTeX, main document `main.tex`.
- **Local:** `tectonic main.tex`, or `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`.

## Versions

| Version | First line of `main.tex` |
|---|---|
| Double-blind submission (current) | `\documentclass[sigconf,anonymous,review,balance=false]{acmart}` |
| arXiv preprint | `\documentclass[sigconf,nonacm,balance=false]{acmart}`, with the real authors filled in |

arXiv needs the `.bbl` file in the upload as well. Overleaf's *Submit > arXiv* adds it.

## Before submission

1. Add city, country and emails of the authors in `main.tex` (hidden while `anonymous` is on). Upload only the PDF for double-blind review: the source contains the names.
2. Replace the three red `[AUTHORS: ...]` notes in `sections/z-mandatory.tex`. They need facts that only the authors know.
3. Double-blind version: link an anonymised copy of the code, not the GitHub, HuggingFace or website address.

## Tables and figures

Do not edit `tables/` or `figures/` by hand. `python scripts/export_paper_en.py` rebuilds them from `results/` (run `scripts/export_tables.py` first if results changed). `tests/test_paper_en.py` checks tables, references and numbers.
