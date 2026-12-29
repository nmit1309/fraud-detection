"""Phần LaTeX trong paper/: số trong bài khớp results/, và các file ghép được vào khung PETS 2027.

Số: tính lại từ CSV, dựng lại đúng cụm chữ, rồi tìm trong bài. Sửa câu chữ quanh một con số thì sửa cụm tương ứng ở đây;
số trong results/ đổi thì test báo cụm nào của bài phải đổi.
"""
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_tables as et  # noqa: E402
import manuscript_fixes as fixes  # noqa: E402
import paper_figures as figs  # noqa: E402
from paper_style import COL1, COL2, pdf_width  # noqa: E402

RES, PAPER = ROOT / "results", ROOT / "paper"
TEX = {f"{d}/{p.stem}": p.read_text(encoding="utf-8") for d in ("sections", "floats") for p in sorted((PAPER / d).glob("*.tex"))}
# Nhãn có sẵn trong khung của nhóm (pets2027-khung.zip) và khoá trong references.bib của khung;
# carlini2022 và bahnsen2013 nằm ở paper/references-bo-sung.bib.
SKELETON_LABELS = {"sec:e1e2", "sec:e3", "sec:e4", "sec:sparkov", "sec:setup", "app:extra"}
BIB_KEYS = {"carlini2022", "bahnsen2013", "mcmahan2017", "jia2019", "liu2022", "ghorbani2019", "zeng2021", "yuan2024"}
num, pct, big = et.num, et.pct, et.big
A1, A01, A100 = r"$\alpha=1$", r"$\alpha=0,1$", r"$\alpha=100$"


def strip_comments(t):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", x) for x in t.splitlines())


def share(x):
    return f"${100 * x:.0f}\\,\\%$"


def e5_claims():
    sur = pd.read_csv(RES / "e5_surplus.csv")
    best = sur.groupby("alpha").sur_best
    mean = sur.groupby("alpha").sur_mean.mean()
    yield f"từ {num(mean.min())} đến {num(mean.max())} AUPRC"
    m = best.mean()
    yield f"{num(m[100], sign=True)} ở {A100}, {num(m[1], sign=True)} ở {A1} và {num(m[0.1], sign=True)} ở {A01}"
    lo = {a: et.t_interval(g)[0] for a, g in best}
    assert lo[100] > 0 > max(lo[1], lo[0.1])                          # "Ở α <= 1, CI 95 % chứa 0"
    s = pd.read_csv(RES / "e5_summary.csv").set_index("alpha")
    yield f"(Gini {num(s.gini_size[1])} ở {A1} và {num(s.gini_size[0.1])} ở {A01})"
    yield f"chia đều ({num(s.gini_shapley[1])} và {num(s.gini_shapley[0.1])};"

    sh = pd.read_csv(RES / "e5_shapley.csv").query("variant == 'min20'")
    neg = sh[sh.shapley < 0]
    assert len(neg) == 1 and neg.alpha.iloc[0] == 0.1 and neg.seed.iloc[0] == 0
    info = pd.read_csv(RES / "e5_bank_info.csv").query("alpha == 0.1 and seed == 0 and variant == 'min20'").set_index("bank_id")
    i = neg.bank_id.iloc[0]
    size = share(info.n_train[i] / info.n_train.sum())
    yield f"giữ {size} dữ liệu train nhưng chỉ có {info.n_fraud_train[i]} ca gian lận"
    yield f"trao cho ngân hàng này {size} phần thưởng"
    v = coalitions()
    full = frozenset(range(5))
    yield f"âm ({num(neg.shapley.iloc[0])}), và bỏ nó ra khỏi liên minh làm AUPRC tăng {num(v[0.1, 0][full - {i}] - v[0.1, 0][full])}"

    one = {a: np.mean([v[a, s][frozenset({b})] for s in range(5) for b in range(5)]) for a in et.ALPHAS}
    yield f"AUPRC trung bình {num(min(one.values()))} đến {num(max(one.values()))}"
    yield f"$v(\\varnothing)$ chỉ là {num(v[1.0, 0][frozenset()], 4)}"
    d = pd.read_csv(RES / "e5_decomposition.csv").term_first_share
    yield f"từ {pct(d.min())} đến {pct(d.max())} tổng Shapley"
    gap = pd.read_csv(RES / "local_mlp_vs_e5.csv").diff_mean          # MLP tự train 100 epoch trừ v({i})
    yield f"trung bình từ {num(gap.min())} đến {num(gap.max())}"
    r = pd.read_csv(RES / "e5_gain_correlation.csv").query("baseline == 'ep100'").set_index("alpha").rho_shapley_gain
    yield f"(trung bình {num(r[100], 2)}, {num(r[1], 2)} và {num(r[0.1], 2)} ở $\\alpha=100$, $1$ và $0,1$)"

    down, up = {}, {}
    for a in et.ALPHAS:
        steps = [v[a, s][S | {b}] < x for s in range(5) for S, x in v[a, s].items() if S for b in full - S]
        down[a] = pct(np.mean(steps))
        up[a] = sum(v[a, s][full - {b}] > v[a, s][full] for s in range(5) for b in range(5))
    yield f"{down[100]} ({A100}), {down[1]} ({A1}) và {down[0.1]} ({A01}) số lần làm AUPRC giảm"
    yield f"Ở {up[100]}, {up[1]} và {up[0.1]} trên 25 cặp"


def coalitions():
    c = pd.read_csv(RES / "e5_coalitions.csv", dtype={"banks": str}, keep_default_na=False).query("variant == 'min20'")
    out = {}
    for a, s, b, x in zip(c.alpha, c.seed, c.banks, pd.to_numeric(c.final_round_auprc)):
        out.setdefault((a, s), {})[frozenset(map(int, b.split("|"))) if b else frozenset()] = x
    return out


def e6_claims():
    k0 = pd.read_csv(RES / "e6_k0_by_eps.csv").set_index("alpha")
    assert k0.loc[1, "inf"] == k0.loc[0.1, "inf"] and k0.loc[1, "1"] == k0.loc[0.1, "1"]
    assert k0["0.5"].eq(0).all()                                      # "với ε = 0,5 không còn cặp nào"
    yield f"{k0.loc[1, 'inf']}/25 cặp muốn tham gia ở cả hai mức"
    yield f"chỉ còn {k0.loc[1, '8']}/25 ({A1}) và {k0.loc[0.1, '8']}/25 ({A01})"
    yield f"còn {k0.loc[1, '1']}/25 ở mỗi mức"

    b = pd.read_csv(RES / "e6_best_choice.csv").set_index(["alpha", "k", "cost_form"])
    assert b.xs(0.05, level="k").n_join.groupby("alpha").nunique().eq(1).all()
    yield f"còn {b.n_join[1.0, 0.05, 'linear']}/25 ({A1}) và {b.n_join[0.1, 0.05, 'linear']}/25 ({A01}) cặp"
    p = pd.read_csv(RES / "e6_choice_pairs.csv")
    p = p[p.participate].assign(dp=lambda x: np.isfinite(x.eps))
    assert not p[p.k <= 0.05].dp.any()
    hi = p[p.k >= 0.1]
    lin, oth = hi[hi.cost_form == "linear"], hi[hi.cost_form != "linear"]
    yield f"{lin.dp.sum()} trong {len(lin)} lựa chọn"
    yield f"so với {oth.dp.sum()} trong {len(oth)} ở hai dạng còn lại"
    late = b[b.index.get_level_values("k") >= 0.2].n_join
    yield f"từ {late.min()} đến {late.max()} cặp tham gia"

    sens = pd.read_csv(RES / "e6_baseline_sensitivity.csv").set_index(["baseline", "alpha"])
    yield f"{sens.k0_join_best['xgb_local', 1.0]}/25 ({A1}) và {sens.k0_join_best['xgb_local', 0.1]}/25 ({A01}) cặp muốn tham gia"
    own = pd.read_csv(RES / "e6_k0_by_eps_own.csv").set_index("alpha")["inf"]
    yield f"mốc MLP là {own[1.0]} và {own[0.1]}"                       # CSV ghi sẵn dạng "14/25"


def loop_summary(part):
    d = pd.read_csv(RES / "e6_loop_summary.csv").query("part == @part and baseline == 'ep100' and order == 'simultaneous' and theta == 0")
    return d[d.cost_form.isin(["any", "linear"])].set_index(["alpha", "eps", "k"])


def loop_claims():
    x = pd.read_csv(RES / "e6_loop_exits.csv").query("part == 'nodp'")
    yield f"trong {len(x)} lần rời khác nhau của vòng lặp~\\eqref{{eq:loop}} khi không DP, AUPRC giảm ở {(x.dv < 0).sum()} lần (thay đổi trung bình {num(x.dv.mean())})"
    s = loop_summary("nodp")
    a, b = ([int(s.loc[(al, np.inf, 0.05), c]) for al in et.ALPHAS] for c in ("n_static", "n_final"))
    yield f"giảm từ {a[0]}, {a[1]} và {a[2]} xuống {b[0]}, {b[1]} và {b[2]} trên 25 ($\\alpha=100$, $1$ và $0,1$)"
    hi = s[s.index.get_level_values("k") >= 0.1]
    assert hi.n_final.eq(0).all() and hi.n_dissolved.eq(5).all() and len(hi) == 9    # "Từ k = 0,1, liên minh tan rã ở cả 5 hạt giống"
    st = pd.read_csv(RES / "e6_loop_stable.csv")
    assert st[st.k >= 0.1].n_inner_stable.eq(0).all()                 # "không liên minh nào mà mọi thành viên đều có lợi ích ròng dương"


def loop_dp_claims():
    s = pd.read_csv(RES / "e6_loop_summary.csv").query("part == 'dp'")
    fin = s[np.isfinite(s.eps)]
    a01, a1 = (fin[fin.alpha == a] for a in (0.1, 1.0))
    assert len(a01) == len(a1) == 5 * 3 * 6                            # 5 mức epsilon, 3 dạng chi phí, 6 mức k
    gone = lambda d: d.n_final.eq(0).all() and d.n_dissolved.eq(5).all()  # noqa: E731
    assert gone(a01)                                                   # "với mọi eps hữu hạn, kể cả khi k = 0"
    assert gone(a1[a1.eps <= 2]) and gone(a1[a1.k >= 0.05])            # "với eps <= 2 hoặc k >= 0,05 ... cả ba dạng chi phí"
    n = s[(s.alpha == 1) & (s.k == 0)].groupby("eps").n_final.agg(["min", "max"])
    assert n["min"].eq(n["max"]).all()                                 # k = 0: ba dạng chi phí là một
    yield (f"còn {n['max'][8.0]}/25 ngân hàng khi $\\eps=8$ và {n['max'][4.0]}/25 khi $\\eps=4$, "
           f"so với {n['max'][np.inf]}/25 khi không DP")
    c = a1[(a1.eps == 8) & (a1.k == 0.02)].set_index("cost_form").n_final
    assert c["saturating"] == 0                                         # "không còn ngân hàng nào nếu chi phí bão hòa"
    yield f"Với $k=0,02$ và $\\eps=8$, còn {c['linear']}/25 nếu chi phí tuyến tính"
    first = pd.read_csv(RES / "e6_loop.csv").query("part == 'dp' and alpha == 0.1 and k == 0")
    first = first[np.isfinite(first.eps)].groupby("seed").n_static.max()
    yield f"ở {int((first <= 1).sum())} hạt giống, ngay lần hỏi đầu đã chỉ còn tối đa một ngân hàng"
    assert not gone(s[(s.alpha == 0.1) & np.isinf(s.eps) & (s.k == 0)])   # "là do DP": không DP thì chưa tan rã hết


def free_rider_claims():
    sens = pd.read_csv(RES / "e6_baseline_sensitivity.csv").set_index(["baseline", "alpha"])
    g = pd.read_csv(RES / "e6_free_rider_groups.csv").set_index(["group", "alpha"])
    j = pd.read_csv(RES / "e6_free_rider.csv").query("cost_form == 'linear' and k == 0.1").set_index(["group", "alpha"])
    fr, ur = g.loc["free_rider"], g.loc["under_rewarded"]
    yield (f"lợi ích trung bình {num(fr.gain_nodp[1], sign=True)} ({A1}) và {num(fr.gain_nodp[0.1], sign=True)} ({A01}) "
           f"nhưng đóng góp gần 0 ({num(fr.contribution[1], sign=True)} và {num(fr.contribution[0.1], sign=True)})")
    yield (f"đóng góp {num(ur.contribution[1], sign=True)} và {num(ur.contribution[0.1], sign=True)} "
           f"nhưng lợi ích chỉ {num(ur.gain_nodp[1], sign=True)} và {num(ur.gain_nodp[0.1], sign=True)}")
    yield (f"AUPRC tự train là {num(fr.local_mlp_auprc[0.1])} so với {num(ur.local_mlp_auprc[0.1])}, còn trung vị số mẫu train gần bằng nhau "
           f"({big(fr.median_n_train[0.1])} và {big(ur.median_n_train[0.1])})")
    yield f"nhóm free-rider cũng nhỏ hơn ({big(fr.median_n_train[1])} so với {big(ur.median_n_train[1])} mẫu)"
    assert j.loc["under_rewarded"].n_join_best.eq(0).all()            # "không còn cặp nào"
    jf = j.loc["free_rider"]
    yield f"{jf.n_join_best[1]}/{jf.n_pairs[1]} và {jf.n_join_best[0.1]}/{jf.n_pairs[0.1]} free-rider còn tham gia"
    assert set(fr.n_pairs) | set(ur.n_pairs) == {5, 6}                # "chỉ có 5 hoặc 6 cặp"
    yield f"(từ {num(sens.rho_gain_contrib.min(), 2)} đến {num(sens.rho_gain_contrib.max(), 2, sign=True)} qua sáu mốc)"
    assert sens.index.get_level_values(0).nunique() == 6


def appendix_claims():
    m = pd.read_csv(RES / "e5_appendix_montecarlo.csv").groupby("m")[["mean_abs_err", "rel_err_vs_mean_phi"]].mean()
    yield f"{num(m.mean_abs_err[5], 2)}, {num(m.mean_abs_err[50], 2)} và {num(m.mean_abs_err[500], 2)} với 5, 50 và 500 hoán vị"
    yield f"{share(m.rel_err_vs_mean_phi[5])}, {share(m.rel_err_vs_mean_phi[50])} và {share(m.rel_err_vs_mean_phi[500])}"
    s = pd.read_csv(RES / "e6_baseline_sensitivity.csv").set_index("baseline").k0_join_best
    mlp, other = s[["ep100", "ep300", "e5_single", "earlystop"]], s[["xgb_local", "local_best"]]
    yield f"{mlp.min()} đến {mlp.max()} với các mốc MLP, nhưng chỉ còn {other.min()} đến {other.max()} với XGBoost"
    c = {k: et.raw(float(f(4.0, 1.0))) for k, f in et.cost_fn(16).items()}
    yield f"ở $\\eps=4$, DP giảm chi phí xuống còn ${c['linear']}k$, so với ${c['log']}k$ (log) và ${c['saturating']}k$ (bão hòa)"


def ext_claims():
    """Mục "Kiểm chứng bổ sung". Mỗi câu "có ý nghĩa" / "chưa có ý nghĩa" có một assert đi kèm."""
    d, one = et.ext("ext_fl_vs_local"), et.one
    f = lambda c, a, s="all10": one(d, seeds=s, fl="fedavg", comparator=c, alpha=a)
    m, x = ([f(c, a) for a in et.ALPHAS] for c in ("mlp_ep100", "xgboost"))
    trio = lambda rs: f"{num(rs[0]['diff'], sign=True)}, {num(rs[1]['diff'], sign=True)} và {num(rs[2]['diff'], sign=True)}"
    assert all(r.p_holm < .05 for r in m) and x[0].p_holm < .05 < x[1].p_holm and x[2].p_holm < .05
    assert all(f("xgboost", a, "new5").p_holm > .05 and f("xgboost", a, "new5")["diff"] > 0 for a in et.ALPHAS)
    sp = pd.read_csv(RES / "fl_vs_local.csv").query("dataset == 'sparkov' and fl == 'fedavg_300' and comparator == 'xgboost'")
    assert len(sp) == 3 and (sp.p_holm > .05).all()                   # "không lặp lại trên Sparkov"
    yield f"FedAvg hơn MLP tự train {trio(m)} AUPRC"
    yield f"mức chênh là {trio(x)}, có ý nghĩa"

    j = et.ext("ext3_dp_lira_summary")
    a, s, h = (one(j, group=g, attack=k) for g, k in (("fraud", "lira"), ("fraud", "server_lira"), ("legit", "lira")))
    assert a.diff_p_holm < .05 < s.diff_p_holm and a["diff"] < 0
    yield f"AUC là {num(a.auc_off)} trên giao dịch gian lận và {num(h.auc_off)} trên giao dịch hợp lệ"
    yield f"giảm còn {num(a.auc_dp)} ($p={num(a.diff_p_holm)[1:]})"
    yield f"AUC là {num(s.auc_off)} khi không DP và {num(s.auc_dp)} ở $\\eps=8$ (CI 95\\,\\% của hiệu: {et.ci(s.diff_ci_low, s.diff_ci_high)})"

    v = et.ext("ext3_dp_compare")
    assert (v[v.comparator != "xgboost"].p_holm > .05).all()
    w = v[(v.comparator == "xgboost") & np.isclose(v.alpha, 1)]
    assert len(w) == 3 and (w.p_holm < .05).all() and (w["diff"] < 0).all()
    low3, low2 = v3_low()
    yield f"qua hạt giống 0--4 là {num(low3)}, so với {num(low2)} của cấu hình chính"

    g = et.ext("ext2_fedxgb_compare").query("fl == 'fedxgb' and comparator == 'fedavg'")
    assert len(g) == 6 and (g.p_holm < .05).all()
    yield f"từ {num(g['diff'].min(), sign=True)} đến {num(g['diff'].max(), sign=True)} AUPRC"

    c = et.ext("cost_compare").query("alert_cost == 2.5 and fl_policy == 'own_val' and fl == 'fedavg'")
    u, k = c[c.dataset == "ulb"], c[(c.dataset == "sparkov") & (c.comparator == "xgb_local")].set_index("alpha")
    assert len(u) == 6 and (u.p_holm > .05).all()
    assert (k.p_holm < .05).to_dict() == {100.0: True, 1.0: False, 0.1: True} and (k["diff"] < 0).all()


def v3_low():
    """AUPRC test thấp nhất ở alpha = 0,1 qua hạt giống 0-4 và eps 8, 4, 2: (v3, v2)."""
    n, o = et.ext("ext3_dp_runs"), et.ext("e3_v2_runs")
    n = n[np.isclose(n.alpha, .1) & (n.seed < 5)].test_last
    o = o[(o.dp == True) & np.isclose(o.alpha, .1) & o.target_epsilon.isin([8, 4, 2])].auprc  # noqa: E712
    assert len(n) == len(o) == 15
    return n.min(), o.min()


def ext_appendix_claims():
    mu = et.ext("ext_mu_tune").groupby("mu").final_val_auprc.mean()
    yield f"vẫn là {num(mu.idxmax(), 2)}."
    c = et.ext("ext_canary_attacks_summary", dtype={"mode": str})
    p = {et.one(c, attack="server", mode=m).diff_p_holm.round(3) for m in ("8", "2")}
    assert len(p) == 1 and min(p) > .05
    yield f"chưa có ý nghĩa ($p={num(p.pop())[1:]})"
    t = et.ext("ext3_dp_tune").groupby(["optimizer", "lr"]).val_last.mean()
    assert t.idxmax() == ("sgd", 1.0)
    v2 = pd.read_csv(RES / "e3_v2_tuning.csv").query("kind == 'tune' and selected")
    assert sorted(v2.seed) == [97, 98, 99]
    yield f"đạt {num(t.max())}, so với {num(v2.final_val_auprc.mean())} của cấu hình chính"
    r = et.ext("ext3_dp_runs")
    assert len(r) == 60 and (r.test_last > 2 * r.base_rate_test).all()
    low = r.loc[r.test_last.idxmin()]
    assert (low.alpha, low.target_epsilon) == (0.1, 2)
    yield f"một lần ở {A01}, $\\eps=2$ chỉ đạt {num(low.test_last)}"


def loop_baseline_claims():
    s = pd.read_csv(RES / "e6_loop_summary.csv").query("part == 'nodp' and order == 'simultaneous' and theta == 0")
    s = s[np.isclose(s.k, .1) & ~s.baseline.isin(["ep100", "earlystop"])]
    assert s.baseline.nunique() == 4
    yield f"tại $k=0,1$ còn tối đa {int(s.n_final.max())}/25 ngân hàng"


@pytest.mark.parametrize("name, claims", [("06i-bo-sung", ext_claims), ("11b-phu-luc-bo-sung", ext_appendix_claims), ("06f-e6", loop_baseline_claims),
                                          ("06e-e5", e5_claims), ("06f-e6", e6_claims), ("06f-e6", loop_claims), ("06f-e6", loop_dp_claims), ("06g-free-rider", free_rider_claims),
                                          ("11a-phu-luc-e5-e6", appendix_claims)])
def test_numbers(name, claims):
    text = " ".join(TEX[f"sections/{name}"].split())
    missing = [c for c in claims() if " ".join(c.split()) not in text]
    assert not missing, "bài không còn khớp results/:\n" + "\n".join(missing)


def test_references_tables_and_figures_exist():
    """Mọi \\ref, \\cite trỏ tới nhãn, khoá có thật; mỗi bảng và mỗi hình được đặt đúng một lần."""
    text = "\n".join(map(strip_comments, TEX.values()))
    labels = re.findall(r"\\label\{([^}]+)\}", text)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text)) <= set(labels) | SKELETON_LABELS
    assert set(sum((x.split(",") for x in re.findall(r"\\cite\{([^}]+)\}", text)), [])) <= BIB_KEYS
    assert sorted(re.findall(r"\\input\{tables/([^}]+)\}", text)) == sorted(et.TABLES)
    assert sorted(re.findall(r"\\includegraphics\[[^]]*\]\{figures/([^}]+)\}", text)) == sorted(figs.FIGURES)


def test_every_e5_e6_float_is_mentioned():
    """Hình, bảng đặt trong sections/ phải được nhắc trong chữ (không tính chú thích của chính nó)."""
    text = "\n".join(strip_comments(t) for k, t in TEX.items() if k.startswith("sections/"))
    prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", "", text, flags=re.S)
    assert set(re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", text)) <= set(re.findall(r"\\ref\{([^}]+)\}", prose))


def test_fix_list_covers_the_other_floats():
    """Hình, bảng đặt trong floats/ (chữ do Chóc viết): danh sách sửa phải chỉ chỗ nhắc tới từng cái, đúng một lần."""
    text = "\n".join(strip_comments(t) for k, t in TEX.items() if k.startswith("floats/"))
    told = re.findall(r"\\ref\{([^}]+)\}", " ".join(m[2] for m in fixes.MENTIONS))
    assert sorted(told) == sorted(re.findall(r"\\label\{([^}]+)\}", text))


def test_fix_list_is_up_to_date():
    assert fixes.OUT.read_text(encoding="utf-8") == fixes.build()


@pytest.mark.parametrize("name", list(TEX))
def test_latex_is_well_formed(name):
    t = strip_comments(TEX[name])
    bare = t.replace(r"\{", "").replace(r"\}", "")
    assert bare.count("{") == bare.count("}")
    assert len(re.findall(r"(?<!\\)\$", t)) % 2 == 0
    stack = []
    for kind, env in re.findall(r"\\(begin|end)\{([^}]+)\}", t):
        assert kind == "begin" or stack.pop() == env
        stack += [env] if kind == "begin" else []
    assert not stack
    assert not re.search("[αεδφμθτ±−∞≤≥∖∅→]", t)          # ký hiệu phải là lệnh toán
    assert "không có lợi ích" not in t                       # quy ước viết của nhóm
    assert not re.search(r"\\paragraph\{[^}]*[A-Z]\.\}", t)     # mẫu PETS tự thêm dấu chấm sau chữ hoa, nên "DP." in thành "DP.."


@pytest.mark.parametrize("name", list(TEX))
def test_floats_follow_the_template(name):
    """PETS: chú thích bảng ở trên, chú thích hình ở dưới, hình nào cũng có \\Description, không dùng \\vspace."""
    t = strip_comments(TEX[name])
    assert r"\vspace" not in t
    for env, body in re.findall(r"\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}", t, flags=re.S):
        assert body.count(r"\caption{") == body.count(r"\label{") == 1
        content = body.index(r"\input{tables/" if env.startswith("table") else r"\includegraphics")
        assert (body.index(r"\caption{") < content) == env.startswith("table")
        assert body.index(r"\label{") > body.index(r"\caption{")
        if env.startswith("figure"):
            assert r"\Description{" in body
            pdf = PAPER / "figures" / (re.search(r"figures/([^}]+)\}", body).group(1) + ".pdf")
            assert abs(pdf_width(pdf) - (COL2 if env == "figure*" else COL1)) < 0.002      # đặt đúng khổ, không phải phóng to thu nhỏ
