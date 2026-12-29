"""Xuất các bảng của bài báo sang LaTeX, chỉ đọc results/, không train.

    $env:PYTHONIOENCODING = "utf-8"
    python scripts/export_tables.py                  # mọi bảng
    python scripts/export_tables.py e6_free_rider    # một bảng

Ghi paper/tables/{tên}.tex, mỗi file chỉ có \\begin{tabular}...\\end{tabular} (cần gói booktabs). Khung table, chú thích và nhãn
nằm ở file phần viết gọi nó (paper/sections, paper/floats), theo quy ước của khung LaTeX PETS 2027.
Số tính từ dữ liệu gốc rồi mới làm tròn 3 chữ số, cùng nguồn với docs/MANUSCRIPT_NUMBERS.md (4 chữ số).
Mọi số viết trong chế độ toán với dấu phẩy thập phân ($0,806 \\pm 0,016$); khung LaTeX của nhóm nạp gói icomma nên dấu phẩy
không bị giãn. Ký hiệu Hy Lạp là lệnh toán, nên biên dịch được bằng pdfLaTeX.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import privacy_cost as pc  # noqa: E402
import report_fl_vs_local as fvl  # noqa: E402
from config import load_config  # noqa: E402
from report_e1_sparkov import load as e1_runs  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "paper" / "tables"
ALPHAS, DP_ALPHAS = [100.0, 1.0, 0.1], [1.0, 0.1]
FORMS = [("linear", "tuyến tính"), ("log", "log"), ("saturating", "bão hòa")]
MODES = ["off_same_cfg", "clip_only", "8", "4", "2", "1", "0.5"]
TABLES = {}


def table(f):
    TABLES[f.__name__] = f
    return f


# ---------------------------------------------------------------- định dạng
def raw(x, d=3, sign=False) -> str:
    """Số để đặt trong $...$: -0.0108 -> -0,011; số làm tròn về 0 thì không mang dấu."""
    s = f"{abs(x):.{d}f}".replace(".", ",")
    if float(f"{x:.{d}f}") == 0:
        return s
    return ("-" if x < 0 else "+" if sign else "") + s


def num(x, d=3, sign=False) -> str:
    return "--" if x is None or pd.isna(x) else f"${raw(x, d, sign)}$"


def short(x) -> str:
    """0.05 -> $0,05$; 100 -> $100$; inf -> $\\infty$."""
    return r"$\infty$" if np.isinf(x) else f"${x:g}$".replace(".", ",")


def pval(p) -> str:
    return "$<0,001$" if p < 0.0005 else num(p)


def mean_std(m, s, d=3, sign=False) -> str:
    return f"${raw(m, d, sign)} \\pm {raw(s, d)}$"


def pm(x, d=3, sign=False) -> str:
    """mean ± std (ddof = 1) qua seed."""
    x = pd.Series(x)
    return mean_std(x.mean(), x.std(), d, sign)


def ci(lo, hi, d=3) -> str:
    return f"$[{raw(lo, d)}; {raw(hi, d)}]$"


def t_interval(x) -> tuple:
    """CI 95 % theo phân phối t của trung bình qua seed."""
    x = pd.Series(x)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std() / len(x) ** 0.5
    return x.mean() - h, x.mean() + h


def big(x) -> str:
    """44246.5 -> $44\\,246,5$ (cách nghìn bằng khoảng trắng mảnh)."""
    s = f"{x:,.1f}".removesuffix(".0")
    return "$" + s.replace(",", r"\,").replace(".", ",") + "$"


def pct(x, d=1) -> str:
    return f"${raw(100 * x, d)}\\,\\%$"


def alpha(a) -> str:
    return f"$\\alpha={f'{a:g}'.replace('.', ',')}$"


def mode_name(m) -> str:
    return {"off_same_cfg": "không DP", "clip_only": "chỉ cắt"}.get(m, f"$\\varepsilon={m.replace('.', ',')}$")


def group(text, ncol) -> str:
    """Dòng tiêu đề nhóm trải hết bảng."""
    return f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{text}}}}} \\\\"


def columns(align) -> int:
    """Số cột của một khai báo tabular; phần @{...} chỉ là khoảng cách giữa hai cột."""
    return len(re.findall("[lcr]", re.sub(r"@\{\\hspace\{[^}]*\}\}", "", align)))


def render(name, align, header, body, source) -> str:
    """header/body: mỗi phần tử là list ô, hoặc một dòng LaTeX viết sẵn (chuỗi)."""
    ncol = columns(align)

    def line(r):
        if isinstance(r, str):
            return r
        if len(r) != ncol:
            raise ValueError(f"{name}: dòng có {len(r)} ô, bảng có {ncol} cột: {r}")
        return " & ".join(r) + r" \\"

    return "\n".join(["% Sinh tự động bằng scripts/export_tables.py, không sửa tay.", f"% Nguồn: {source}",
                      f"\\begin{{tabular}}{{{align}}}", r"\toprule", *map(line, header), r"\midrule", *map(line, body),
                      r"\bottomrule", r"\end{tabular}", ""])


# ---------------------------------------------------------------- E1, E2
def seed_mean(runs) -> pd.Series:
    """(alpha, seed) -> AUPRC; mô hình tự train: trung bình các ngân hàng trong seed trước."""
    return runs.groupby(["alpha", "seed"]).auprc.mean()


def uniform_runs() -> pd.DataFrame:
    """FedAvg với trọng số 1/N thay cho n_i/n, 100 vòng; chỉ chạy ở alpha = 0,1."""
    r = pd.read_csv(RES / "e2_runs.csv", encoding="utf-8-sig")
    return r[(r.setting == "fedavg_uniform") & (r.variant == "min20")]


def auprc_rows(ds) -> list:
    r = e1_runs()[ds]
    r = r[r.variant == "min20"]
    fl, comp = fvl.fl_runs(ds), fvl.comparators(ds)
    pick = lambda setting, model: r[(r.setting == setting) & (r.model == model)]  # noqa: E731
    blocks = [
        ("Tập trung (gộp dữ liệu 5 ngân hàng)", [("XGBoost", pick("central", "xgboost")), ("MLP", pick("central", "mlp")),
                                                ("Hồi quy logistic", pick("central", "logreg"))]),
        ("Học liên kết, không DP", [("FedAvg, 100 vòng", pick("fedavg", "mlp"))]
         + ([("FedProx, 100 vòng", fl["fedprox_100"][0]), ("FedAvg trọng số đều", uniform_runs())] if ds == "ulb" else [])
         + [("FedAvg, 300 vòng", fl["fedavg_300"][0])]),
        ("Tự train (trung bình 5 ngân hàng)", [("XGBoost", pick("local", "xgboost")), ("MLP (mốc chính)", pick("local", "mlp")),
                                              ("Hồi quy logistic", pick("local", "logreg")),
                                              ("Chọn theo validation", comp["local_best"][0])])]
    rows = []
    for i, (title, models) in enumerate(blocks):
        rows += ([r"\midrule"] if i else []) + [group(title, 4)]
        for lab, d in models:
            s = seed_mean(d)
            rows.append([lab] + [pm(s[a]) if a in s.index.get_level_values(0) else "--" for a in ALPHAS])
    return rows


@table
def e1_auprc():
    return dict(align="lccc", header=[["Mô hình"] + [alpha(a) for a in ALPHAS]], body=auprc_rows("ulb"),
                source="results/e1_runs.csv, e1_local_ep100_runs.csv, e1_local_best_runs.csv, e2_runs.csv, e3_v2_runs.csv")


def gain_rows(ds, fls) -> list:
    f = pd.read_csv(RES / "fl_vs_local.csv")
    f = f[f.dataset == ds].set_index(["fl", "comparator", "alpha"])
    rows = []
    for i, (fl, lab) in enumerate(fls):
        rows += ([r"\midrule"] if i else []) + [group(lab, 8)]
        for comp, cl in [("mlp_ep100", "MLP"), ("xgboost", "XGBoost")]:
            for j, a in enumerate(a for a in ALPHAS if (fl, comp, a) in f.index):
                x = f.loc[(fl, comp, a)]
                rows.append(["" if j else cl, short(a), num(x["diff"], sign=True), ci(x.ci_low, x.ci_high), pval(x.p), pval(x.p_holm),
                             f"{int(x.seeds_won)}/{int(x.n_seed)}", f"{int(x.n_gain_global_pos)}/{int(x.n_pairs)}"])
    return rows


GAIN_HEAD = [["Mốc tự train", r"$\alpha$", "Hiệu AUPRC", r"CI 95\,\%", "$p$", "$p$ (Holm)", "Hạt giống thắng", "Cặp có lợi"]]


@table
def e2_gain():
    return dict(align="lccccccc", header=GAIN_HEAD, source="results/fl_vs_local.csv",
                body=gain_rows("ulb", [("fedavg_100", "FedAvg, 100 vòng"), ("fedprox_100", r"FedProx ($\mu=0,01$), 100 vòng")]))


@table
def e2_mu():
    """Chọn mu của FedProx trên validation (alpha = 0,1, seed 0); mu = 0 là FedAvg, lấy ở vòng cuối của E1."""
    m = pd.read_csv(RES / "e2_fedprox_mu_sweep.csv").sort_values("mu")
    r = e1_runs()["ulb"].query("variant == 'min20' and setting == 'fedavg' and alpha == 0.1 and seed == 0").run_id.iloc[0]
    h = pd.read_csv(RES / "e1_history.csv").query("run_id == @r").sort_values("round").iloc[-1]
    body = [["$0$ (FedAvg)", num(h.val_auprc), num(h.test_auprc)]]
    body += [[short(x.mu) + (" (được chọn)" if x.selected else ""), num(x.final_val_auprc), num(x.final_test_auprc)] for x in m.itertuples()]
    return dict(align="lcc", header=[[r"$\mu$", "Validation gộp", "Test toàn cục"]], body=body,
                source="results/e2_fedprox_mu_sweep.csv, e1_history.csv")


# ---------------------------------------------------------------- E3, E4
def vs_local(prefix, suffix=""):
    v = pd.read_csv(RES / f"{prefix}_vs_local{suffix}.csv")
    return v.assign(mode=v["mode"].astype(str)).set_index(["alpha", "mode"]).sort_index()


def side_by_side(titles, names) -> tuple:
    """(khai báo cột, các dòng tiêu đề) cho các khối cột đặt cạnh nhau; hai khối cách nhau 14 pt, kẻ ngang không lấn vào khoảng trống đó."""
    n, gap, last = len(names), r"@{\hspace{14pt}}", len(titles) - 1
    top = "".join(f" & \\multicolumn{{{n}}}{{c{gap if i < last else ''}}}{{{t}}}" for i, t in enumerate(titles)) + r" \\"
    rule = "".join(f"\\cmidrule(l{{{3 if i == 0 else 0}pt}}r{{{14 if i < last else 3}pt}}){{{n * i + 2}-{n * i + n + 1}}}" for i in range(len(titles)))
    return "l" + gap.join(["c" * n] * len(titles)), [top, rule, ["Mức riêng tư"] + names * len(titles)]


def dp_table(prefix) -> dict:
    """Mỗi alpha một khối 6 cột, đặt cạnh nhau; hàng là mức riêng tư."""
    d = pd.read_csv(RES / f"{prefix}_summary.csv", encoding="utf-8-sig")
    d, v, x = d.assign(mode=d["mode"].astype(str)).set_index(["alpha", "mode"]), vs_local(prefix), vs_local(prefix, "_xgb_local")
    alphas = [a for a in ALPHAS if (a, "8") in d.index]

    def cells(a, m):
        r, y = d.loc[(a, m)], v.loc[(a, m)]
        return [mean_std(r.auprc_mean, r.auprc_std), num(r.worst_mean), f"{int(r.n_collapsed)}/{int(r.n_runs)}", num(y.diff_mean, sign=True),
                ci(y.ci_low, y.ci_high), f"{int(y.n_gain_global_pos)}/{int(y.n_pairs)}"]

    align, head = side_by_side([f"{alpha(a)} (tự train: MLP {num(v.loc[(a, '8')].local_mean)}, XGBoost {num(x.loc[(a, '8')].local_mean)})" for a in alphas],
                               ["AUPRC", "Tệ nhất", "Sụp", "Hiệu", r"CI 95\,\%", "Có lợi"])
    return dict(align=align, header=head, body=[[mode_name(m)] + sum((cells(a, m) for a in alphas), []) for m in MODES if (alphas[0], m) in d.index],
                source=f"results/{prefix}_summary.csv, {prefix}_vs_local.csv, {prefix}_vs_local_xgb_local.csv")


@table
def e3_dp():
    return dp_table("e3_v2")


@table
def e3_xgb():
    """Như cột Hiệu của e3_dp nhưng so với XGBoost tự train. Quy ước của nhóm: so với XGBoost thì luôn báo hiệu, CI, p gốc và p Holm."""
    v = vs_local("e3_v2", "_xgb_local")

    def cells(a, m):
        y = v.loc[(a, m)]
        return [num(y.diff_mean, sign=True), ci(y.ci_low, y.ci_high), pval(y.p), pval(y.p_holm), f"{int(y.n_gain_global_pos)}/{int(y.n_pairs)}"]

    align, head = side_by_side([f"{alpha(a)} (XGBoost tự train: {num(v.loc[(a, '8')].local_mean)})" for a in DP_ALPHAS],
                               ["Hiệu AUPRC", r"CI 95\,\%", "$p$", "$p$ (Holm)", "Có lợi"])
    return dict(align=align, header=head, body=[[mode_name(m)] + cells(1.0, m) + cells(0.1, m) for m in MODES],
                source="results/e3_v2_vs_local_xgb_local.csv")


@table
def e4_mia():
    d = pd.read_csv(RES / "e4_mia_summary.csv")
    d = d[d.scope == "pooled"].assign(mode=lambda x: x["mode"].astype(str).replace("off300", "off_same_cfg"))
    lb = d.groupby(["alpha", "mode"]).eps_lb_max.max()                      # qua mọi nhóm mẫu và mọi cách tấn công
    d = d[d.attack == "loss"].set_index(["group", "alpha", "mode"])

    def cell(g, a, m):
        x = d.loc[(g, a, m)]
        return f"{num(x.auc_mean)} {ci(x.auc_ci_low, x.auc_ci_high)}"

    body = [[mode_name(m)] + [cell(g, a, m) for g in ("fraud", "legit") for a in DP_ALPHAS] + [num(lb[a, m], 2) for a in DP_ALPHAS] for m in MODES]
    head = [r" & \multicolumn{2}{c}{Mẫu gian lận} & \multicolumn{2}{c}{Mẫu hợp lệ} & \multicolumn{2}{c}{$\varepsilon$ thực nghiệm} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", ["Mức riêng tư"] + [alpha(a) for a in DP_ALPHAS] * 3]
    return dict(align="lcccccc", header=head, body=body, source="results/e4_mia_summary.csv")


# ---------------------------------------------------------------- E5
@table
def e5_shapley():
    s = pd.read_csv(RES / "e5_summary.csv").set_index("alpha")
    sur, dec = pd.read_csv(RES / "e5_surplus.csv"), pd.read_csv(RES / "e5_decomposition.csv").set_index("alpha")
    body = []
    for a in ALPHAS:
        x = sur[sur.alpha == a].sur_best
        body.append([short(a), num(x.mean(), sign=True), ci(*t_interval(x)), num(s.gini_size[a]), num(s.gini_shapley[a]),
                     pct(dec.term_first_share[a])])
    head = [r" & \multicolumn{2}{c}{Hơn ngân hàng tốt nhất} & \multicolumn{2}{c}{Hệ số Gini} & Hạng tử \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            [r"$\alpha$", "AUPRC", r"CI 95\,\%", "Theo số mẫu", "Shapley", "đầu"]]
    return dict(align="lccccc", header=head, body=body, source="results/e5_surplus.csv, e5_summary.csv, e5_decomposition.csv")


@table
def e5_value_by_size():
    d = pd.read_csv(RES / "e5_value_by_size.csv").set_index(["alpha", "size"])
    body = [[f"${n}$"] + [mean_std(d["mean"][a, n], d["std"][a, n]) for a in ALPHAS] for n in range(1, 6)]
    return dict(align="cccc", header=[["$|S|$"] + [alpha(a) for a in ALPHAS]], body=body, source="results/e5_value_by_size.csv")


# ---------------------------------------------------------------- E6
def cost_fn(eps_cap):
    pc.EPS_MAX = float(eps_cap)
    return {"linear": pc.cost_linear, "log": pc.cost_log, "saturating": pc.cost_saturating}


@table
def e6_cost():
    cfg = load_config(ROOT / "configs" / "e6.yaml")
    f, eps = cost_fn(cfg["eps_cap"]), [*map(float, cfg["eps"]), np.inf]
    body = [[lab.capitalize()] + [num(float(f[k](e, 1.0))) if np.isfinite(e) else "$1$" for e in eps] for k, lab in FORMS]
    return dict(align="lcccccc", header=[["Dạng"] + [short(e) for e in eps]], body=body, source="src/privacy_cost.py, configs/e6.yaml")


@table
def e6_participation():
    b = pd.read_csv(RES / "e6_best_choice.csv").set_index(["alpha", "k", "cost_form"])
    dp = [c for c in b.columns if c.startswith("n_eps_") and c != "n_eps_inf"]
    ks = sorted(b.index.get_level_values("k").unique())

    def cell(a, form, k):
        x = b.loc[(a, k, form)]
        n = int(x[dp].sum())
        return f"{int(x.n_join)}" + (f" ({n})" if n else "")

    body = []
    for i, a in enumerate(DP_ALPHAS):
        body += ([r"\midrule"] if i else []) + [group(alpha(a), 1 + len(ks))]
        body += [[lab.capitalize()] + [cell(a, form, k) for k in ks] for form, lab in FORMS]
    return dict(align="l" + "c" * len(ks), header=[["Dạng chi phí", f"$k={ks[0]:g}$"] + [short(k) for k in ks[1:]]], body=body,
                source="results/e6_best_choice.csv")


BASELINES = [("ep100", "MLP 100 epoch (mốc chính)"), ("ep300", "MLP 300 epoch"), ("e5_single", "FedAvg một ngân hàng"),
             ("xgb_local", "XGBoost"), ("local_best", "Chọn theo validation"), ("earlystop", "MLP dừng sớm")]


@table
def e6_baseline():
    d = pd.read_csv(RES / "e6_baseline_sensitivity.csv").set_index(["baseline", "alpha"])
    cols = ["k0_join_best", "join_k0.05_linear", "join_k0.1_linear"]
    body = [[lab] + [str(int(d.loc[(b, a), c])) for a in DP_ALPHAS for c in cols] for b, lab in BASELINES]
    head = [" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{alpha(a)}}}" for a in DP_ALPHAS) + r" \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", ["Mốc tự train"] + ["$k=0$", "$0,05$", "$0,1$"] * 2]
    return dict(align="lcccccc", header=head, body=body, source="results/e6_baseline_sensitivity.csv")


@table
def e6_free_rider():
    g = pd.read_csv(RES / "e6_free_rider_groups.csv").set_index(["alpha", "group"])
    j = pd.read_csv(RES / "e6_free_rider.csv")
    j = j[j.cost_form == "linear"].set_index(["alpha", "group", "k"]).n_join_best
    lab = {"free_rider": "Free-rider", "under_rewarded": "Góp nhiều, lợi ít", "other": "Còn lại"}
    body = []
    for i, a in enumerate(DP_ALPHAS):
        body += ([r"\midrule"] if i else []) + [group(alpha(a), 7)]
        for k, name in lab.items():
            x = g.loc[(a, k)]
            body.append([name, num(x.gain_nodp, sign=True), num(x.contribution, sign=True), num(x.local_mlp_auprc)]
                        + [f"{j[a, k, c]}/{int(x.n_pairs)}" for c in (0.05, 0.1, 0.2)])
    head = [r" & & & & \multicolumn{3}{c}{Còn tham gia} \\", r"\cmidrule(lr){5-7}",
            ["Nhóm", "Lợi ích", "Đóng góp", "Tự train", "$k=0,05$", "$0,1$", "$0,2$"]]
    return dict(align="lcccccc", header=head, body=body, source="results/e6_free_rider_groups.csv, e6_free_rider.csv")


@table
def e6_loop():
    """Số ngân hàng còn lại: hỏi một lần -> sau vòng lặp tham gia. Mốc chính, rời cùng lúc khi U <= 0, chi phí tuyến tính."""
    d = pd.read_csv(RES / "e6_loop_summary.csv").query("baseline == 'ep100' and order == 'simultaneous' and theta == 0")
    d = d[d.cost_form.isin(["any", "linear"])].set_index(["part", "alpha", "eps", "k"]).sort_index()
    ks = sorted(d.index.get_level_values("k").unique())

    def row(lab, *key):
        return [lab] + [f"${int(d.n_static[(*key, k)])}{{\\to}}{int(d.n_final[(*key, k)])}$" for k in ks]

    body = [group("Không DP, 100 vòng (mô hình của E5)", 1 + len(ks))] + [row(alpha(a), "nodp", a, np.inf) for a in ALPHAS]
    for a in DP_ALPHAS:
        eps = sorted({e for p, x, e, _ in d.index if p == "dp" and x == a and e >= 4}, reverse=True)   # eps <= 2: xem chú thích
        if eps:
            body += [r"\midrule", group(f"{alpha(a)}, 300 vòng (mô hình của E3)", 1 + len(ks))]
            body += [row("không DP" if np.isinf(e) else mode_name(f"{e:g}"), "dp", a, e) for e in eps]
    return dict(align="l" + "c" * len(ks), header=[["", f"$k={ks[0]:g}$"] + [short(k) for k in ks[1:]]], body=body,
                source="results/e6_loop_summary.csv")


# ---------------------------------------------------------------- dataset thứ hai
@table
def sparkov_auprc():
    return dict(align="lccc", header=[["Mô hình"] + [alpha(a) for a in ALPHAS]], body=auprc_rows("sparkov"),
                source="results/e1_sparkov_runs.csv, e1_sparkov_ep100_runs.csv, e1_sparkov_local_ep100_runs.csv, "
                       "e1_sparkov_local_best_runs.csv, e3_sparkov_runs.csv")


@table
def sparkov_gain():
    return dict(align="lccccccc", header=GAIN_HEAD, body=gain_rows("sparkov", [("fedavg_300", "FedAvg, 300 vòng")]),
                source="results/fl_vs_local.csv")


@table
def sparkov_dp():
    return dp_table("e3_sparkov")


# ---------------------------------------------------------------- thí nghiệm bổ sung (docs/EXT_REPORT.md)
def one(d, **k):
    """Đúng một dòng của d khớp mọi điều kiện."""
    for c, v in k.items():
        d = d[np.isclose(d[c], v) if isinstance(v, float) else d[c] == v]
    if len(d) != 1:
        raise ValueError(f"{k}: {len(d)} dòng")
    return d.iloc[0]


def ext(name, **kw):
    return pd.read_csv(RES / f"{name}.csv", **kw)


def diff_ci(r, d="diff", lo="ci_low", hi="ci_high"):
    return [num(r[d], sign=True), ci(r[lo], r[hi])]


@table
def ext_ten_seeds():
    """Không DP, ULB: phân tích chính 10 hạt giống và phân tích lặp lại chỉ trên hạt giống mới 5-9."""
    d, body = ext("ext_fl_vs_local"), []
    for i, (fl, name, comps) in enumerate([("fedavg", "FedAvg", [("mlp_ep100", "MLP"), ("xgboost", "XGBoost")]),
                                           ("fedprox", r"FedProx ($\mu=0,01$)", [("mlp_ep100", "MLP"), ("xgboost", "XGBoost"), ("fedavg", "FedAvg")])]):
        body += ([r"\midrule"] if i else []) + [group(name, 8)]
        for c, lab in comps:
            for j, a in enumerate(ALPHAS):
                r, n = (one(d, seeds=s, fl=fl, comparator=c, alpha=a) for s in ("all10", "new5"))
                body.append(["" if j else lab, short(a), *diff_ci(r), pval(r.p_holm), f"{int(r.seeds_won)}/10", num(n["diff"], sign=True), pval(n.p_holm)])
    head = [r" & & \multicolumn{4}{c}{10 hạt giống (0--9)} & \multicolumn{2}{c}{Chỉ hạt giống mới (5--9)} \\", r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
            ["Mốc", r"$\alpha$", "Hiệu AUPRC", r"CI 95\,\%", "$p$ (Holm)", "Hạt giống thắng", "Hiệu AUPRC", "$p$ (Holm)"]]
    return dict(align="lccccccc", header=head, body=body, source="results/ext_fl_vs_local.csv")


@table
def ext_dp_v3():
    """Cấu hình DP tinh chỉnh lại (v3) so với cấu hình chính của E3 (v2) và mô hình tự train."""
    d, body = ext("ext3_dp_compare"), []
    for i, a in enumerate(DP_ALPHAS):
        body += ([r"\midrule"] if i else []) + [group(alpha(a), 10)]
        for e in (8, 4, 2):
            o, m, x = (one(d, comparator=c, seeds=s, alpha=a, epsilon=e) for c, s in (("v2", "0-4"), ("mlp_ep100", "0-9"), ("xgboost", "0-9")))
            body.append([mode_name(str(e)), num(o.comp_mean), num(o.v3_mean), pval(o.p_holm), *diff_ci(m), pval(m.p_holm), *diff_ci(x), pval(x.p_holm)])
    head = [r" & \multicolumn{3}{c}{So với v2 (5 hạt giống)} & \multicolumn{3}{c}{Trừ MLP tự train (10 hạt giống)} & \multicolumn{3}{c}{Trừ XGBoost tự train (10 hạt giống)} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
            ["", "v2", "v3", "$p$ (Holm)"] + ["Hiệu", r"CI 95\,\%", "$p$ (Holm)"] * 2]
    return dict(align="lccccccccc", header=head, body=body, source="results/ext3_dp_compare.csv")


ATTACKERS = [("final", "Người ngoài"), ("participant", "Ngân hàng tham gia"), ("server", "Máy chủ")]


@table
def ext_canary():
    d, body = ext("ext_canary_attacks_summary", dtype={"mode": str}), []
    for a, lab in ATTACKERS:
        r = {m: one(d, attack=a, mode=m) for m in ("off", "clip_only", "8", "2")}
        body.append([lab] + [num(x.auc_mean) for x in r.values()] + [pval(r["8"].diff_p_holm), pval(r["2"].diff_p_holm)])
    head = [r" & \multicolumn{4}{c}{AUC} & \multicolumn{2}{c}{$p$ (Holm)} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
            ["Kẻ tấn công", "không DP", "chỉ cắt", mode_name("8"), mode_name("2"), mode_name("8"), mode_name("2")]]
    return dict(align="lcccccc", header=head, body=body, source="results/ext_canary_attacks_summary.csv")


@table
def ext_lira():
    """LiRA trên giao dịch thật; p Holm chỉ có ở hai kiểm định chính (gian lận: LiRA và máy chủ + LiRA)."""
    d, body = ext("ext3_dp_lira_summary"), []
    for i, (g, lab) in enumerate([("fraud", "Giao dịch gian lận"), ("legit", "Giao dịch hợp lệ")]):
        body += ([r"\midrule"] if i else []) + [group(lab, 7)]
        for a, name in [("loss", "Loss, mô hình cuối"), ("lira", "LiRA, mô hình cuối"), ("participant_lira", "Ngân hàng tham gia + LiRA"), ("server_lira", "Máy chủ + LiRA")]:
            r = one(d, group=g, attack=a)
            body.append([name, num(r.auc_off), num(r.auc_dp), *diff_ci(r, lo="diff_ci_low", hi="diff_ci_high"), pval(r.diff_p), "--" if pd.isna(r.diff_p_holm) else pval(r.diff_p_holm)])
    return dict(align="lcccccc", header=[["Tấn công", "không DP", mode_name("8"), "Hiệu AUC", r"CI 95\,\%", "$p$", "$p$ (Holm)"]], body=body,
                source="results/ext3_dp_lira_summary.csv")


@table
def ext_fedxgb():
    d, body = ext("ext2_fedxgb_compare"), []
    for i, (ds, lab) in enumerate([("ulb", "ULB, 10 hạt giống"), ("sparkov", "Sparkov, 5 hạt giống")]):
        body += ([r"\midrule"] if i else []) + [group(lab, 8)]
        for a in ALPHAS:
            x, f = (one(d, dataset=ds, fl="fedxgb", comparator=c, alpha=a) for c in ("xgb_local", "fedavg"))
            body.append([alpha(a), mean_std(x.a_mean, x.a_std), *diff_ci(x), pval(x.p_holm), *diff_ci(f), pval(f.p_holm)])
    head = [r" & & \multicolumn{3}{c}{Trừ XGBoost tự train} & \multicolumn{3}{c}{Trừ FedAvg} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            ["", "AUPRC"] + ["Hiệu", r"CI 95\,\%", "$p$ (Holm)"] * 2]
    return dict(align="lccccccc", header=head, body=body, source="results/ext2_fedxgb_compare.csv")


@table
def ext_cost():
    """Tỉ lệ tiết kiệm chi phí, kiểm định chính: 2,50 mỗi cảnh báo, ngưỡng chọn trên validation của từng ngân hàng."""
    d, body = ext("cost_compare"), []
    d = d[(d.alert_cost == 2.5) & (d.fl_policy == "own_val")]
    for i, (ds, lab) in enumerate([("ulb", "ULB, 10 hạt giống"), ("sparkov", "Sparkov, 5 hạt giống")]):
        body += ([r"\midrule"] if i else []) + [group(lab, 7)]
        for a in ALPHAS:
            x = [one(d, dataset=ds, fl="fedavg", comparator=c, alpha=a) for c in ("mlp_local", "xgb_local")]
            body.append([alpha(a)] + [c for r in x for c in (*diff_ci(r), pval(r.p_holm))])
    head = [r" & \multicolumn{3}{c}{Trừ MLP tự train} & \multicolumn{3}{c}{Trừ XGBoost tự train} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            [""] + ["Hiệu", r"CI 95\,\%", "$p$ (Holm)"] * 2]
    return dict(align="lcccccc", header=head, body=body, source="results/cost_compare.csv")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    names = sys.argv[1:] or list(TABLES)
    if bad := set(names) - set(TABLES):
        raise SystemExit(f"Không có bảng {sorted(bad)}; chọn trong {list(TABLES)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for n in names:
        (OUT / f"{n}.tex").write_text(render(n, **TABLES[n]()), encoding="utf-8", newline="\n")
        print("ghi", (OUT / f"{n}.tex").relative_to(ROOT))


if __name__ == "__main__":
    main()
