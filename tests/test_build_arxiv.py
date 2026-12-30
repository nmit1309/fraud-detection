"""arXiv package built from paper_en/ (scripts/build_arxiv.py)."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_arxiv as ba  # noqa: E402


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return ba.build(tmp_path_factory.mktemp("arxiv"), draft=True)


def tex(package):
    return {k: v for k, v in package.items() if k.endswith(".tex")}


def test_names_are_shown_and_class_is_not_anonymous(package):
    main = package["main.tex"]
    assert ba.NAMED in main and "anonymous" not in main
    assert main.count(r"\author{") == 3


def test_source_has_no_comments(package):
    for name, text in tex(package).items():
        assert not re.search(r"(?<!\\)%[^\n]", text), name


def test_escaped_percent_signs_survive():
    assert ba.strip_comments("a 95\\,\\% CI % note\n% gone\nb%\n") == "a 95\\,\\% CI %\nb%\n"


def test_every_referenced_file_is_included(package):
    text = "\n".join(tex(package).values())
    for f in re.findall(r"\\input\{([^}]+)\}", text):
        assert f"{f}.tex" in package
    for f in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", text):
        assert f"{f}.pdf" in package
    assert all(re.fullmatch(r"[A-Za-z0-9_+\-.,=/]+", name) for name in package)  # characters arXiv accepts


def test_no_empty_acknowledgements(package):
    assert not re.search(r"\\begin\{acks\}\s*\\end\{acks\}", package["sections/z-mandatory.tex"])


def test_open_author_notes_stop_the_final_build(tmp_path, monkeypatch):
    paper = tmp_path / "paper_en"
    import shutil
    shutil.copytree(ba.PAPER, paper, ignore=shutil.ignore_patterns("build"))
    monkeypatch.setattr(ba, "PAPER", paper)
    z = paper / "sections" / "z-mandatory.tex"
    clean = re.sub(r"(?m)^\\todo\{.*\n", "", z.read_text(encoding="utf-8"))
    z.write_text(clean + "\\todo{open question}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="open question"):
        ba.build(tmp_path / "out")
    z.write_text(clean, encoding="utf-8")
    assert "todo" not in "".join(tex(ba.build(tmp_path / "out")).values())
