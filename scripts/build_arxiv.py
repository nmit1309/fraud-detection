"""Build the arXiv source package (author names shown) from the double-blind paper in paper_en/.

    python scripts/build_arxiv.py            # stops while [AUTHORS: ...] notes are left
    python scripts/build_arxiv.py --draft    # keeps the notes, for proofreading only

Output (not committed): paper_en/build/arxiv/ and paper_en/build/arxiv-source.zip. paper_en/ itself is not changed.
arXiv publishes the uploaded source and an announced version cannot be withdrawn completely, so comments are removed here and
unfinished notes stop the build. arXiv runs BibTeX itself, so no .bbl is needed; if one is added it must be called main.bbl.
"""
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_en"
OUT = PAPER / "build"
BLIND = r"\documentclass[sigconf,anonymous,review,balance=false]{acmart}"
NAMED = r"\documentclass[sigconf,nonacm,balance=false]{acmart}"
TODO_MACRO = re.compile(r"(?m)^\\newcommand\{\\todo\}.*\n")


def strip_comments(tex: str) -> str:
    """Drop comment lines and trailing comments. A trailing % is kept, because it also suppresses the line break."""
    tex = re.sub(r"(?m)^[ \t]*%.*\n?", "", tex)
    return re.sub(r"(?m)(?<!\\)%.+$", "%", tex)


def named_main(tex: str) -> str:
    if tex.count(BLIND) != 1:
        raise SystemExit("main.tex: expected exactly one double-blind \\documentclass line")
    return tex.replace(BLIND, NAMED)


def build(out: Path = OUT, draft: bool = False) -> dict:
    """Write the package and return {path in the package: text or bytes}."""
    main = named_main(strip_comments((PAPER / "main.tex").read_text(encoding="utf-8")))
    files = {}
    for name in re.findall(r"\\input\{([^}]+)\}", main):
        files[f"{name}.tex"] = strip_comments((PAPER / f"{name}.tex").read_text(encoding="utf-8"))
    for name in re.findall(r"\\input\{([^}]+)\}", "\n".join(files.values())):
        files[f"{name}.tex"] = strip_comments((PAPER / f"{name}.tex").read_text(encoding="utf-8"))
    # an acknowledgements block without text would print an empty heading once the names are shown
    files = {k: re.sub(r"\\begin\{acks\}\s*\\end\{acks\}\n*", "", v) for k, v in files.items()}
    body = "\n".join(files.values())
    if r"\todo{" in body and not draft:
        notes = re.findall(r"\\todo\{([^\n]*)\}", body)
        raise SystemExit("Not built, notes for the authors are left in sections/z-mandatory.tex:\n- " + "\n- ".join(notes))
    files["main.tex"] = main if draft else TODO_MACRO.sub("", main)
    for name in ("acmart.cls", "popets.sty", "ACM-Reference-Format.bst", "references.bib"):
        files[name] = (PAPER / name).read_bytes()
    for name in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", body):
        files[f"{name}.pdf"] = (PAPER / f"{name}.pdf").read_bytes()

    folder = out / "arxiv"
    # only files are removed: OneDrive can hold a folder open, and then deleting it fails half way
    for old in [f for f in folder.rglob("*") if f.is_file()]:
        old.unlink()
    with zipfile.ZipFile(_mkdir(out) / "arxiv-source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            data = data.encode("utf-8") if isinstance(data, str) else data
            _mkdir((folder / name).parent)
            (folder / name).write_bytes(data)
            z.writestr(name, data)
    return files


def _mkdir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


if __name__ == "__main__":
    unknown = set(sys.argv[1:]) - {"--draft"}
    if unknown:
        raise SystemExit(f"unknown argument: {', '.join(sorted(unknown))}")
    built = build(draft="--draft" in sys.argv)
    print(f"{len(built)} files -> {OUT / 'arxiv-source.zip'}")
