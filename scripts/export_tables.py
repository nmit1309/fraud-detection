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


def render(name, align, header, body, source) -> str:
    """header/body: mỗi phần tử là list ô, hoặc một dòng LaTeX viết sẵn (chuỗi)."""
    ncol = len(re.findall("[lcr]", align))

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


def auprc_rows(ds) -> list:
    r = e1_runs()[ds]
    r = r[r.variant == "min20"]
    fl, comp = fvl.fl_runs(ds), fvl.comparators(ds)
    pick = lambda setting, model: r[(r.setting == setting) & (r.model == model)]  # noqa: E731
    blocks = [
        ("Tập trung (gộp dữ liệu 5 ngân hàng)", [("XGBoost", pick("central", "xgboost")), ("MLP", pick("central", "mlp")),
                                                ("Hồi quy logistic", pick("central", "logreg"))]),
        ("Học liên kết, không DP", [("FedAvg, 100 vòng", pick("fedavg", "mlp"))]
         + ([("FedProx, 100 vòng", fl["fedprox_100"][0])] if "fedprox_100" in fl else [])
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
        rows += ([r"\midrule"] if i else []) + [group(lab, 7)]
        for comp, cl in [("mlp_ep100", "MLP"), ("xgboost", "XGBoost")]:
            for j, a in enumerate(a for a in ALPHAS if (fl, comp, a) in f.index):
                x = f.loc[(fl, comp, a)]
                rows.append(["" if j else cl, short(a), num(x["diff"], sign=True), ci(x.ci_low, x.ci_high), pval(x.p_holm),
                             f"{int(x.seeds_won)}/{int(x.n_seed)}", f"{int(x.n_gain_global_pos)}/{int(x.n_pairs)}"])
    return rows


GAIN_HEAD = [["Mốc tự train", r"$\alpha$", "Hiệu AUPRC", r"CI 95\,\%", r"$p$ (Holm)", "Seed thắng", "Cặp có lợi"]]


@table
def e2_gain():
    return dict(align="lcccccc", header=GAIN_HEAD, source="results/fl_vs_local.csv",
                body=gain_rows("ulb", [("fedavg_100", "FedAvg, 100 vòng"), ("fedprox_100", r"FedProx ($\mu=0,01$), 100 vòng")]))


# ---------------------------------------------------------------- E3, E4
def dp_table(prefix) -> dict:
    """Mỗi alpha một khối 5 cột, đặt cạnh nhau; hàng là mức riêng tư."""
    d = pd.read_csv(RES / f"{prefix}_summary.csv", encoding="utf-8-sig")
    v = pd.read_csv(RES / f"{prefix}_vs_local.csv")
    d, v = (x.assign(mode=x["mode"].astype(str)).set_index(["alpha", "mode"]) for x in (d, v))
    alphas = [a for a in ALPHAS if (a, "8") in d.index]

    def cells(a, m):
        x, y = d.loc[(a, m)], v.loc[(a, m)]
        return [mean_std(x.auprc_mean, x.auprc_std), f"{int(x.n_collapsed)}/{int(x.n_runs)}", num(y.diff_mean, sign=True),
                ci(y.ci_low, y.ci_high), f"{int(y.n_gain_global_pos)}/{int(y.n_pairs)}"]

    body = [[mode_name(m)] + sum((cells(a, m) for a in alphas), []) for m in MODES if (alphas[0], m) in d.index]
    head = ["".join(f" & \\multicolumn{{5}}{{c}}{{{alpha(a)} (MLP tự train: {num(v.loc[a].local_mean.iloc[0])})}}" for a in alphas) + r" \\",
            "".join(f"\\cmidrule(lr){{{5 * i + 2}-{5 * i + 6}}}" for i in range(len(alphas))),
            ["Mức riêng tư"] + ["AUPRC", "Sụp", "Hiệu", r"CI 95\,\%", "Có lợi"] * len(alphas)]
    return dict(align="l" + "ccccc" * len(alphas), header=head, body=body,
                source=f"results/{prefix}_summary.csv, {prefix}_vs_local.csv")


@table
def e3_dp():
    return dp_table("e3_v2")


@table
def e4_mia():
    d = pd.read_csv(RES / "e4_mia_summary.csv")
    d = d[(d.scope == "pooled") & (d.attack == "loss")]
    d = d.assign(mode=d["mode"].astype(str).replace("off300", "off_same_cfg")).set_index(["group", "alpha", "mode"])

    def cell(g, a, m):
        x = d.loc[(g, a, m)]
        return f"{num(x.auc_mean)} {ci(x.auc_ci_low, x.auc_ci_high)}"

    body = [[mode_name(m)] + [cell(g, a, m) for g in ("fraud", "legit") for a in DP_ALPHAS] for m in MODES]
    head = [r" & \multicolumn{2}{c}{Mẫu gian lận} & \multicolumn{2}{c}{Mẫu hợp lệ} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", ["Mức riêng tư"] + [alpha(a) for a in DP_ALPHAS] * 2]
    return dict(align="lcccc", header=head, body=body, source="results/e4_mia_summary.csv")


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
        body += ([r"\midrule"] if i else [])
        for n, (k, name) in enumerate(lab.items()):
            x = g.loc[(a, k)]
            body.append([short(a) if n == 0 else "", name, str(int(x.n_pairs)), num(x.gain_nodp, sign=True), num(x.contribution, sign=True),
                         num(x.local_mlp_auprc), big(x.median_n_train), big(x.median_n_fraud_train)]
                        + [f"{j[a, k, c]}/{int(x.n_pairs)}" for c in (0.05, 0.1, 0.2)])
    head = [r" & & & & & & \multicolumn{2}{c}{Trung vị trong train} & \multicolumn{3}{c}{Còn tham gia} \\",
            r"\cmidrule(lr){7-8}\cmidrule(lr){9-11}",
            [r"$\alpha$", "Nhóm", "Số cặp", "Lợi ích", "Đóng góp", "MLP tự train", "Số mẫu", "Ca gian lận", "$k=0,05$", "$0,1$", "$0,2$"]]
    return dict(align="llccccccccc", header=head, body=body, source="results/e6_free_rider_groups.csv, e6_free_rider.csv")


# ---------------------------------------------------------------- dataset thứ hai
@table
def sparkov_auprc():
    return dict(align="lccc", header=[["Mô hình"] + [alpha(a) for a in ALPHAS]], body=auprc_rows("sparkov"),
                source="results/e1_sparkov_runs.csv, e1_sparkov_ep100_runs.csv, e1_sparkov_local_ep100_runs.csv, "
                       "e1_sparkov_local_best_runs.csv, e3_sparkov_runs.csv")


@table
def sparkov_gain():
    return dict(align="lcccccc", header=GAIN_HEAD, body=gain_rows("sparkov", [("fedavg_300", "FedAvg, 300 vòng")]),
                source="results/fl_vs_local.csv")


@table
def sparkov_dp():
    return dp_table("e3_sparkov")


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
