"""Bảng LaTeX và hình của bài báo: dựng được từ results/, đúng số cột, không sót ký tự LaTeX không đọc được."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_tables as et  # noqa: E402
import paper_figures as figs  # noqa: E402
from paper_style import COL1, COL2, apply_style, pdf_width, save_fig, vn  # noqa: E402


def test_num():
    assert et.num(0.0625) == "$0,062$" and et.num(-0.0108) == "$-0,011$" and et.num(0.066, sign=True) == "$+0,066$"
    assert et.num(-0.0004) == "$0,000$"        # không viết "-0,000"
    assert et.num(np.nan) == "--"
    assert et.mean_std(0.8062, 0.0155) == r"$0,806 \pm 0,015$" and et.pct(0.903) == r"$90,3\,\%$"
    assert et.big(44246.5) == r"$44\,246,5$" and et.big(31.0) == "$31$"
    assert et.short(np.inf) == r"$\infty$" and et.short(0.05) == "$0,05$"
    assert vn(-0.5) == "−0,5" and vn(100.0) == "100"


def test_columns():
    assert et.columns("lcc") == 3 and et.columns(r"lcc@{\hspace{14pt}}cc") == 5


def test_render_rejects_wrong_width():
    with pytest.raises(ValueError):
        et.render("x", "lcc", [["a", "b", "c"]], [["1", "2"]], "nguồn")


@pytest.mark.parametrize("name", list(et.TABLES))
def test_table(name):
    t = et.render(name, **et.TABLES[name]())
    assert t.count("{") == t.count("}")
    assert re.findall(r"\\(?:begin|end)\{(\w+)\}", t) == ["tabular"] * 2 and r"\caption" not in t   # khung và chú thích ở sections/, floats/
    body = "\n".join(x for x in t.splitlines() if not x.startswith("%"))
    assert not re.search("[αεδφμ±−∞≤≥∖∅]", body)   # ký hiệu phải là lệnh toán, để pdfLaTeX cũng đọc được
    assert not re.search(r"(?<!\\)%", body)          # % chưa thoát sẽ nuốt phần còn lại của dòng
    assert "nan" not in body


@pytest.mark.parametrize("name", list(et.TABLES))
def test_table_rows_fill_every_column(name):
    """Kể cả dòng viết sẵn: tổng số cột (\\multicolumn tính theo độ rộng) phải bằng số cột của bảng."""
    spec = et.TABLES[name]()
    t, ncol = et.render(name, **spec), et.columns(spec["align"])
    rows = t[t.index(r"\toprule"):t.index(r"\bottomrule")].split("\n")
    for r in (r for r in rows if r.endswith(r"\\")):
        cells = re.split(r"(?<!\\)&", r.removesuffix(r"\\"))
        spans = [re.match(r"\s*\\multicolumn\{(\d+)\}", c) for c in cells]
        assert sum(int(m.group(1)) if m else 1 for m in spans) == ncol, r
    for lo, hi in re.findall(r"\\cmidrule\([^)]*\)\{(\d+)-(\d+)\}", t):
        assert 1 <= int(lo) <= int(hi) <= ncol


def test_participation_table_matches_csv():
    b = pd.read_csv(ROOT / "results" / "e6_best_choice.csv").set_index(["alpha", "k", "cost_form"]).n_join
    rows = [r for r in et.TABLES["e6_participation"]()["body"] if isinstance(r, list)]
    ks = sorted(b.index.get_level_values("k").unique())
    want = [[b[a, k, f] for k in ks] for a in et.DP_ALPHAS for f, _ in et.FORMS]
    assert [[int(c.split()[0]) for c in r[1:]] for r in rows] == want


@pytest.mark.parametrize("name", list(figs.FIGURES))
def test_figure(name, tmp_path):
    apply_style()
    fig = figs.FIGURES[name]()
    assert fig._suptitle is None                                      # tiêu đề nằm ở chú thích, không nằm trong ảnh
    pdf, png = save_fig(fig, name, tmp_path)
    assert min(abs(pdf_width(pdf) - w) for w in (COL1, COL2)) < 0.002        # đúng khổ một hoặc hai cột của PETS 2027
    assert png.stat().st_size > 5000
