"""English deliverables (paper_en/, website/, poster/, README.md, HuggingFace cards).

Every decimal number in them must occur in the generated tables or in the Vietnamese reports, whose numbers are checked against
results/ by other tests. This catches typing errors, not a correct number in the wrong place.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_paper_en as ex  # noqa: E402

PAPER = ROOT / "paper_en"
SECTIONS = {p.name: p.read_text(encoding="utf-8") for p in sorted((PAPER / "sections").glob("*.tex"))}
ALL = "\n".join(SECTIONS.values())
OTHER = ["website/index.html", "website/demo.html", "poster/poster.tex", "poster/talk.md", "README.md",
         "release/huggingface/dataset/README.md", "release/huggingface/model/README.md"]
# numbers that are not in our reports: results quoted from Roth et al. (checked against arXiv:2603.13617) and Yang et al. (95.5, not re-checked),
# and the rounded AUPRC of one run in results/e1_ext_repro_runs.csv
EXTRA = {"02-related-work.tex": {"95.5", "0.903", "0.643", "0.925", "0.920", "0.889", "0.879", "0.791"}, "README.md": {"0.7843"},
         "website/demo.html": {"23.75"}}  # last step of the time-of-day slider
NUMBER = re.compile(r"(?<![\d./:a-zA-Z{])\d+\.\d+(?![\d./]|\d*(?:em|mm|pt|rem|cm))")


def strip(t):
    t = re.sub(r"(?s)<style>.*?</style>|<!--.*?-->", "", t)
    t = re.sub(r"https?://\S+|doi:\S+|arXiv:\S+|CC BY 4\.0|cc-by-4\.0", "", t)
    t = re.sub(r"(?<!\\)%.*", "", t) if "\\section" in t or "\\begin{document}" in t else t
    return re.sub(r"\\(?:includegraphics|vspace|setlength|fontsize|renewcommand)\S*", "", t)


@pytest.fixture(scope="module")
def known():
    src = [*(ROOT / "docs").glob("*.md"), ROOT / "LIMITATIONS.md", ROOT / "README.vi.md",
           *(ROOT / "paper").rglob("*.tex"), *(ROOT / "configs").glob("*.yaml"), *(PAPER / "tables").glob("*.tex")]
    text = "\n".join(p.read_text(encoding="utf-8") for p in src)
    return {n.replace(",", ".") for n in re.findall(r"\d+[.,]\d+", text)}


@pytest.mark.parametrize("name", [*SECTIONS, *OTHER])
def test_numbers_occur_in_results_documents(name, known):
    text = SECTIONS.get(name) or (ROOT / name).read_text(encoding="utf-8")
    missing = sorted({n for n in NUMBER.findall(strip(text)) if n not in known} - EXTRA.get(name, set()))
    assert not missing


def test_tables_are_current(tmp_path, monkeypatch):
    before = {p.name: p.read_text(encoding="utf-8") for p in (PAPER / "tables").glob("*.tex")}
    monkeypatch.setattr(ex, "OUT", tmp_path)
    ex.tables()
    after = {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "tables").glob("*.tex")}
    assert before == after


def test_references_resolve():
    labels = re.findall(r"\\label\{([^}]+)\}", ALL)
    assert len(labels) == len(set(labels))
    body = ALL + "".join(p.read_text(encoding="utf-8") for p in (PAPER / "tables").glob("*.tex"))
    assert set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body)) <= set(labels)
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"@\w+\{(\w+),", bib)
    cited = {k.strip() for c in re.findall(r"\\cite\{([^}]+)\}", ALL) for k in c.split(",")}
    assert cited == set(keys) and len(keys) == len(set(keys))
    for f in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", ALL):
        assert (PAPER / f"{f}.pdf").exists(), f
    for f in re.findall(r"\\input\{([^}]+)\}", ALL):
        assert (PAPER / f"{f}.tex").exists(), f


def test_template_requirements():
    main = (PAPER / "main.tex").read_text(encoding="utf-8")
    z = SECTIONS["z-mandatory.tex"]
    order = [z.index(f"\\begin{{{e}}}") for e in ("acks", "ethics", "openscience", "ai")]
    assert order == sorted(order)
    assert main.index("z-mandatory") < main.index("\\bibliography{") < main.index("a-appendix")
    assert "github.com" not in ALL + main and "huggingface.co" not in ALL + main  # double blind


@pytest.mark.parametrize("name", [*SECTIONS, *OTHER])
def test_no_vietnamese(name):
    text = SECTIONS.get(name) or (ROOT / name).read_text(encoding="utf-8")
    text = text.replace("README.vi.md#dataset-2-sparkov-e1-và-e3-rút-gọn", "")
    text = re.sub("Nguyễn Phương Vy|Lê Anh Minh|Nguyễn Thiện Hùng|Slide tiến độ 24/12/2026", "", text)
    assert not re.findall(r"[ăâđêôơưĂÂĐÊÔƠƯạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", text)


def test_website_files_exist():
    html = (ROOT / "website/index.html").read_text(encoding="utf-8")
    for f in re.findall(r'src="([^"]+)"', html):
        assert (ROOT / "website" / f).read_bytes() == (PAPER / f).read_bytes(), f
