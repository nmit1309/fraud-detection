"""Ghi docs/MANUSCRIPT_NUMBERS.md: mọi số dùng trong bài, mỗi bảng ghi file CSV nguồn. Chỉ đọc results/, không train.

    $env:PYTHONIOENCODING = "utf-8"
    python scripts/manuscript_numbers.py

Chạy sau mọi bước của README (E1–E6, Sparkov, report_fl_vs_local.py, report_e5_e6.py, e6_baseline_compare.py).
Quy ước: min20, seed 0–4, AUPRC test toàn cục ở vòng cuối; số thập phân dấu phẩy, 4 chữ số; CI 95 % t qua 5 seed
(4 bậc tự do); p là t-test cặp theo seed; p Holm hiệu chỉnh qua 3 α (2 α ở E3) trong cùng (FL, mốc); "seed
thắng" là số seed hiệu > 0; "cặp gain_global > 0" là số (ngân hàng, seed) có AUPRC FL − AUPRC mốc của chính
ngân hàng đó > 0, trên 25.

Mean ± std của mô hình local: trung bình 5 ngân hàng trong mỗi seed, rồi mean ± std (ddof 1) qua 5 seed, như
report_e1.summary. Dòng MLP local 100 epoch / XGBoost local phải trùng results/e1_summary.csv (có assert).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import report_fl_vs_local as fvl  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "docs" / "MANUSCRIPT_NUMBERS.md"
ALPHAS = [100.0, 1.0, 0.1]

FL_LABEL = {"fedavg_100": "FedAvg 100 vòng", "fedavg_300": "FedAvg 300 vòng (off, cấu hình E3)",
            "fedprox_100": "FedProx 100 vòng (μ = 0,01)"}
COMP_LABEL = {"mlp_ep100": "MLP local 100 epoch (mốc chính)", "mlp_ep300": "MLP local 300 epoch (độ nhạy)",
              "mlp_earlystop": "MLP local dừng sớm (mốc cũ, phụ lục)", "xgboost": "XGBoost local",
              "local_best": "local chọn theo validation", "logreg": "LR local",
              "e5_single": "v({i}) của E5", "oracle_test_bound": "cận trên chọn theo test (không triển khai được)"}
COMP_ORDER = list(COMP_LABEL)
MODE_LABEL = {"off": "off (FedAvg E1, 100 vòng)", "off_same_cfg": "off (300 vòng)", "clip_only": "chỉ cắt (ε = ∞)"}
E3_COMP = [("", "MLP local 100 epoch (mốc chính)"), ("_ep300", "MLP local 300 epoch (độ nhạy)"),
           ("_xgb_local", "XGBoost local"), ("_local_best", "local chọn theo validation")]
E6_BASE = {"": "MLP local 100 epoch (mốc chính)", "_earlystop": "MLP local dừng sớm (mốc cũ)",
           "_ep300": "MLP local 300 epoch", "_xgb_local": "XGBoost local", "_local_best": "local chọn theo validation",
           "_e5_single": "v({i}) của E5"}
FORM_LABEL = {"linear": "tuyến tính", "log": "log", "saturating": "bão hoà"}

lines: list[str] = []


def num(x, d=4, sign=False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def pval(p) -> str:
    if p is None or np.isnan(p):
        return "–"
    return "< 0,0001" if p < 1e-4 else num(p)


def alpha_s(a) -> str:
    return {100.0: "100", 1.0: "1", 0.1: "0,1"}[float(a)]


def eps_s(m) -> str:
    m = str(m)
    return MODE_LABEL.get(m, f"ε = {m.replace('.', ',')}")


def md_table(df: pd.DataFrame) -> None:
    lines.append("| " + " | ".join(map(str, df.columns)) + " |")
    lines.append("|" + "---|" * len(df.columns))
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def h(text: str, level=2) -> None:
    lines.extend(["#" * level + " " + text, ""])


def p(text: str) -> None:
    lines.extend([text, ""])


def src(*files) -> None:
    """Mỗi phần tử: "tên.csv" hoặc "tên.csv (ghi chú)"; ghi chú để ngoài backtick."""
    out = []
    for f in files:
        name, _, note = f.partition(" ")
        out.append(f"`results/{name}`" + (f" {note}" if note else ""))
    p("Nguồn: " + ", ".join(out) + ".")


# ---------------------------------------------------------------- mean ± std mọi mô hình
def seed_means(runs: pd.DataFrame) -> pd.DataFrame:
    """(alpha, seed) -> AUPRC; local: trung bình các ngân hàng trong seed."""
    return runs.groupby(["alpha", "seed"], as_index=False).auprc.mean()


def mean_std_table(ds: str, e1_summary: str) -> pd.DataFrame:
    rows = []
    s = pd.read_csv(RES / e1_summary, encoding="utf-8-sig")
    s = s[s.variant == "min20"]
    for model, lab in [("logreg", "LR tập trung"), ("mlp", "MLP tập trung (bản chính)"), ("xgboost", "XGBoost tập trung")]:
        r = s[(s.setting == "central") & (s.model == model)].set_index("alpha").auprc
        rows.append([lab] + [str(r.get(a, "–")).replace(".", ",") for a in ALPHAS])
    comps = fvl.comparators(ds)
    fls = fvl.fl_runs(ds)
    check = {"mlp_ep100": "mlp", "xgboost": "xgboost", "logreg": "logreg"}
    for c in COMP_ORDER:
        if c not in comps:
            continue
        sm = seed_means(comps[c][0])
        g = sm.groupby("alpha").auprc.agg(["mean", "std", "count"])
        if c in check:  # phải trùng e1_summary
            ref = s[(s.setting == "local") & (s.model == check[c])].set_index("alpha").auprc
            for a in ALPHAS:
                assert ref[a].split(" ± ")[0] == f"{g.loc[a, 'mean']:.4f}", (ds, c, a, ref[a], g.loc[a, "mean"])
        lab = COMP_LABEL[c]
        rows.append([lab] + [f"{num(g.loc[a, 'mean'])} ± {num(g.loc[a, 'std'])}" if a in g.index else "–"
                             for a in ALPHAS])
    for f in ["fedavg_100", "fedprox_100", "fedavg_300"]:
        if f not in fls:
            continue
        g = seed_means(fls[f][0]).groupby("alpha").auprc.agg(["mean", "std"])
        rows.append([FL_LABEL[f]] + [f"{num(g.loc[a, 'mean'])} ± {num(g.loc[a, 'std'])}" if a in g.index else "–"
                                     for a in ALPHAS])
    return pd.DataFrame(rows, columns=["Mô hình", "α = 100", "α = 1", "α = 0,1"])


def diff_table(f: pd.DataFrame, fl: str) -> pd.DataFrame:
    d = f[f.fl == fl].copy()
    d["o"] = d.comparator.map({c: i for i, c in enumerate(COMP_ORDER)})
    d = d.sort_values(["o", "alpha"], ascending=[True, False])
    return pd.DataFrame({
        "Mốc": d.comparator.map(COMP_LABEL), "α": d.alpha.map(alpha_s),
        "FL": d.fl_mean.map(num), "mốc": d.local_mean.map(num), "Hiệu": d["diff"].map(lambda x: num(x, sign=True)),
        "CI 95 %": [f"[{num(a)}; {num(b)}]" for a, b in zip(d.ci_low, d.ci_high)],
        "p": d.p.map(pval), "p Holm": d.p_holm.map(pval), "seed thắng": d.seeds_won.astype(int).astype(str) + "/5",
        "cặp gain_global > 0": d.n_gain_global_pos.astype(int).astype(str) + "/" + d.n_pairs.astype(int).astype(str),
    })


def e3_table(fname: str) -> pd.DataFrame:
    d = pd.read_csv(RES / fname)
    order = {"off": 0, "off_same_cfg": 1, "clip_only": 2, "8": 3, "4": 4, "2": 5, "1": 6, "0.5": 7}
    d["mode"] = d["mode"].astype(str)
    d = d.assign(o=d["mode"].map(order)).sort_values(["alpha", "o"], ascending=[False, True])
    return pd.DataFrame({
        "α": d.alpha.map(alpha_s), "Mode": d["mode"].map(eps_s), "mốc": d.local_mean.map(num),
        "Hiệu FL − mốc": d.diff_mean.map(lambda x: num(x, sign=True)),
        "CI 95 %": [f"[{num(a)}; {num(b)}]" for a, b in zip(d.ci_low, d.ci_high)],
        "p": d.p.map(pval), "p Holm": d.p_holm.map(pval), "seed thắng": d.wins.astype(int).astype(str) + "/5",
        "cặp gain_global > 0": d.n_gain_global_pos.astype(int).astype(str) + "/" + d.n_pairs.astype(int).astype(str),
    })


def e3_abs(fname: str) -> pd.DataFrame:
    d = pd.read_csv(RES / fname, encoding="utf-8-sig")
    d["mode"] = d["mode"].astype(str)
    order = {"off": 0, "off_same_cfg": 1, "clip_only": 2, "8": 3, "4": 4, "2": 5, "1": 6, "0.5": 7}
    d = d.assign(o=d["mode"].map(order)).sort_values(["alpha", "o"], ascending=[False, True])
    return pd.DataFrame({"α": d.alpha.map(alpha_s), "Mode": d["mode"].map(eps_s),
                         "AUPRC toàn cục": [f"{num(m)} ± {num(s)}" for m, s in zip(d.auprc_mean, d.auprc_std)],
                         "Ngân hàng tệ nhất": [f"{num(m)} ± {num(s)}" for m, s in zip(d.worst_mean, d.worst_std)],
                         "Số lần sụp": d.n_collapsed.astype(int).astype(str) + "/" + d.n_runs.astype(int).astype(str)})


# ---------------------------------------------------------------- các phần
def part_a(f):
    h("a. E1/E2 trên ULB")
    p("Mean ± std qua 5 seed (min20). MLP tập trung bản chính là bản dừng sớm. FedAvg 300 vòng chỉ có ở α = 1 và 0,1 "
      "(E3 v2, mode off_same_cfg).")
    md_table(mean_std_table("ulb", "e1_summary.csv"))
    src("e1_summary.csv (tập trung)", "e1_local_ep100_runs.csv", "e1_local_ep300_runs.csv", "e1_runs.csv",
        "e1_local_best_runs.csv", "e5_coalitions.csv", "local_best_choice.csv", "e2_runs.csv (FedProx)",
        "e3_v2_runs.csv (FedAvg 300 vòng)")
    for fl in ["fedavg_100", "fedprox_100"]:
        h(f"{FL_LABEL[fl]} trừ từng mốc", 3)
        md_table(diff_table(f[f.dataset == "ulb"], fl))
        src("fl_vs_local.csv" + f" (dataset = ulb, fl = {fl})")
    p("Cận trên chọn theo test chỉ để tham khảo, không phải mốc. v({i}) của E5 là FedAvg chỉ với ngân hàng i.")


def part_b():
    h("b. E3 v2 trên ULB (FL + DP)")
    p("AUPRC tuyệt đối (mean ± std qua 5 seed). Sụp = AUPRC ≤ 2 × tỉ lệ gian lận của test toàn cục, không loại khỏi "
      "trung bình. Chi phí DP ở α = 0,1 và ε ≤ 2 đo trong ngân sách 300 vòng (chưa hội tụ).")
    md_table(e3_abs("e3_v2_summary.csv"))
    src("e3_v2_summary.csv")
    for suf, lab in E3_COMP:
        h(f"FL (mỗi mode) − {lab}", 3)
        md_table(e3_table(f"e3_v2_vs_local{suf}.csv"))
        src(f"e3_v2_vs_local{suf}.csv")


def part_c(f):
    h("c. Sparkov")
    h("E1: mean ± std mọi mô hình", 3)
    p("MLP tập trung bản chính: dừng sớm, trần 100 epoch. FedAvg 300 vòng = mode off_same_cfg của E3 Sparkov "
      "(có ở cả 3 α; α = 100 chỉ để chẩn đoán).")
    md_table(mean_std_table("sparkov", "e1_sparkov_summary.csv"))
    src("e1_sparkov_summary.csv (tập trung)", "e1_sparkov_local_ep100_runs.csv", "e1_sparkov_local_ep300_runs.csv",
        "e1_sparkov_ep100_runs.csv (dừng sớm)", "e1_sparkov_local_best_runs.csv", "e1_sparkov_runs.csv",
        "e3_sparkov_runs.csv")
    for fl in ["fedavg_100", "fedavg_300"]:
        h(f"{FL_LABEL[fl]} trừ từng mốc", 3)
        md_table(diff_table(f[f.dataset == "sparkov"], fl))
        src("fl_vs_local.csv" + f" (dataset = sparkov, fl = {fl})")
    p("Trên Sparkov, local chọn theo validation chọn XGBoost ở 75/75 ô, nên trùng XGBoost local. Dòng XGBoost local "
      "của bảng FedAvg 300 vòng là so sánh chính trên Sparkov.")
    h("E3: AUPRC tuyệt đối", 3)
    md_table(e3_abs("e3_sparkov_summary.csv"))
    src("e3_sparkov_summary.csv")
    for suf, lab in E3_COMP:
        h(f"E3 Sparkov: FL (mỗi mode) − {lab}", 3)
        md_table(e3_table(f"e3_sparkov_vs_local{suf}.csv"))
        src(f"e3_sparkov_vs_local{suf}.csv")


def part_d():
    h("d. E6: lựa chọn ε và tham gia")
    p("Mốc chính MLP local 100 epoch. U = gain_global(ε) − c(ε; k); mỗi cặp (ngân hàng, seed) chọn ε có U lớn nhất, "
      "tham gia nếu U > 0. ε = ∞ là không DP. `eps_cap` = 16. Ô: số cặp tham gia / 25; trong ngoặc: số cặp chọn "
      "ε hữu hạn (DP), kèm phân bố ε. Lưới E6 chỉ có α = 1 và α = 0,1 (không chạy α = 100).")
    b = pd.read_csv(RES / "e6_best_choice.csv")
    eps_cols = [c for c in b.columns if c.startswith("n_eps_") and c != "n_eps_inf"]

    def cell(r):
        dp = {c[6:]: int(r[c]) for c in eps_cols if r[c] > 0}
        n_dp = sum(dp.values())
        if n_dp == 0:
            return f"{int(r.n_join)}"
        det = ", ".join(f"{v}×ε{k.replace('.', ',')}" for k, v in dp.items())
        return f"{int(r.n_join)} (DP {n_dp}: {det})"

    b["cell"] = b.apply(cell, axis=1)
    for a in ALPHAS:
        if a not in set(b.alpha):
            continue
        t = b[b.alpha == a].pivot(index="k", columns="cost_form", values="cell")
        t = t[[c for c in FORM_LABEL if c in t.columns]].rename(columns=FORM_LABEL)
        t.insert(0, "k", [num(k, 2) for k in t.index])
        h(f"α = {alpha_s(a)}", 3)
        md_table(t.reset_index(drop=True))
    src("e6_best_choice.csv", "e6_choice_pairs.csv (từng cặp)")

    h("k = 0: số cặp tham gia nếu mọi ngân hàng dùng cùng một ε", 3)
    k0 = pd.read_csv(RES / "e6_k0_by_eps.csv")
    k0.columns = ["α"] + [eps_s(c) if c != "inf" else "ε = ∞ (không DP)" for c in k0.columns[1:]]
    for c in k0.columns[1:]:
        k0[c] = k0[c].astype(int).astype(str) + "/25"
    k0["α"] = k0["α"].map(alpha_s)
    md_table(k0)
    src("e6_k0_by_eps.csv")

    h("Độ nhạy theo mốc local", 3)
    s = pd.read_csv(RES / "e6_baseline_sensitivity.csv")
    base = {"ep100": "MLP local 100 epoch (chính)", "earlystop": "MLP local dừng sớm (mốc cũ)", "ep300": "MLP local 300 epoch",
            "xgb_local": "XGBoost local", "local_best": "local chọn theo validation", "e5_single": "v({i}) của E5"}
    s["o"] = s.baseline.map({b_: i for i, b_ in enumerate(base)})
    s = s.sort_values(["o", "alpha"], ascending=[True, False])
    eps_k0 = [c for c in s.columns if c.startswith("k0_join_eps_")]
    t = pd.DataFrame({"Mốc": s.baseline.map(base), "α": s.alpha.map(alpha_s), "k = 0, ε tốt nhất": s.k0_join_best})
    for c in eps_k0:
        e = c.replace("k0_join_eps_", "")
        t[f"k = 0, ε = {'∞' if e == 'inf' else e.replace('.', ',')}"] = s[c]
    for k in ["0.05", "0.1", "0.2"]:
        t[f"k = {k.replace('.', ',')} (tt/log/bh)"] = [f"{x}/{y}/{z}" for x, y, z in
                                                     zip(s[f"join_k{k}_linear"], s[f"join_k{k}_log"], s[f"join_k{k}_saturating"])]
    t["free-rider / khác / under"] = [f"{x}/{y}/{z}" for x, y, z in zip(s.n_free_rider, s.n_other, s.n_under_rewarded)]
    t["free-rider tham gia (k = 0,1, tt)"] = s.free_rider_join_k0_1_linear if "free_rider_join_k0_1_linear" in s else s["free_rider_join_k0.1_linear"]
    t["ρ lợi ích–đóng góp"] = s.rho_gain_contrib.map(lambda x: num(x, 2, sign=True))
    md_table(t)
    p("Số cặp tham gia trên 25. tt/log/bh = chi phí tuyến tính / log / bão hoà.")
    src("e6_baseline_sensitivity.csv", "e6_best_choice_{mốc}.csv")


def part_e():
    h("e. Free-rider (mốc MLP local 100 epoch, đóng góp leave-one-out)")
    p("Nhóm chia theo trung vị TRONG từng (α, seed): free_rider = lợi ích không DP > trung vị và đóng góp < trung vị; "
      "under_rewarded = ngược lại. Lợi ích thấp (và AUPRC local cao trong seed) của under_rewarded nằm sẵn trong "
      "định nghĩa nhóm, không phải phát hiện.")
    g = pd.read_csv(RES / "e6_free_rider_groups.csv")
    g = g.sort_values(["alpha", "group"], ascending=[False, True])
    md_table(pd.DataFrame({
        "α": g.alpha.map(alpha_s), "Nhóm": g.group, "Số cặp": g.n_pairs, "Lợi ích không DP (TB)": g.gain_nodp.map(num),
        "Đóng góp LOO (TB)": g.contribution.map(lambda x: num(x, sign=True)),
        "Trung vị số gian lận train": g.median_n_fraud_train.map(lambda x: num(x, 1)),
        "Trung vị n_train": g.median_n_train.map(lambda x: num(x, 1)), "AUPRC MLP local (TB)": g.local_mlp_auprc.map(num),
        "gain_own (TB, mô tả)": g.gain_own_nodp.map(lambda x: num(x, sign=True)),
        "gain_own > 0": g.n_gain_own_pos.astype(int).astype(str) + "/" + g.n_gain_own.astype(int).astype(str)}))
    src("e6_free_rider_groups.csv")

    h("Tham gia theo nhóm", 3)
    fr = pd.read_csv(RES / "e6_free_rider.csv")
    fr = fr.sort_values(["alpha", "cost_form", "k", "group"], ascending=[False, True, True, True])
    fr["cell"] = fr.n_join_best.astype(str) + " / " + fr.n_join_nodp.astype(str) + " (của " + fr.n_pairs.astype(str) + ")"
    for a in ALPHAS:
        sub = fr[fr.alpha == a]
        if not len(sub):
            continue
        t = sub.pivot_table(index=["cost_form", "k"], columns="group", values="cell", aggfunc="first").reset_index()
        t["cost_form"] = t.cost_form.map(FORM_LABEL)
        t["k"] = t.k.map(lambda x: num(x, 2))
        t = t.rename(columns={"cost_form": "Chi phí"})
        h(f"α = {alpha_s(a)}", 4)
        md_table(t)
    p("Ô: số cặp tham gia khi chọn ε tốt nhất / khi buộc không DP (của số cặp trong nhóm).")
    src("e6_free_rider.csv")

    h("Trước/sau khi đổi mốc local (dừng sớm → 100 epoch)", 3)
    o = pd.read_csv(RES / "e6_free_rider_old_new.csv")
    rows = []
    for a in sorted(o.alpha.unique(), reverse=True):
        x = o[o.alpha == a]
        ct = pd.crosstab(x.group_old, x.group_new)
        for go in ct.index:
            for gn in ct.columns:
                if ct.loc[go, gn]:
                    n_col = int(x[(x.group_old == go) & (x.group_new == gn)].collapsed_old.sum())
                    rows.append([alpha_s(a), go, gn, int(ct.loc[go, gn]), n_col])
    md_table(pd.DataFrame(rows, columns=["α", "Nhóm (mốc cũ)", "Nhóm (mốc mới)", "Số cặp", "trong đó ô sụp cũ"]))
    s = o.groupby("alpha").agg(n=("seed", "size"), changed=("group_changed", "sum"), collapsed=("collapsed_old", "sum"),
                               gain_old=("gain_nodp_old", "mean"), gain_new=("gain_nodp_new", "mean")).reset_index()
    s = s.sort_values("alpha", ascending=False)
    md_table(pd.DataFrame({"α": s.alpha.map(alpha_s), "Số cặp": s.n, "Đổi nhóm": s.changed.astype(int),
                           "Ô sụp (mốc cũ)": s.collapsed.astype(int), "Lợi ích không DP, mốc cũ (TB)": s.gain_old.map(num),
                           "mốc mới (TB)": s.gain_new.map(num)}))
    src("e6_free_rider_old_new.csv")


def part_f(f):
    h("f. gain_own: số cặp dương theo α (mô tả)")
    p("gain_own = AUPRC FL − AUPRC mốc trên test RIÊNG của ngân hàng (vài chục ca gian lận, CI bootstrap rộng "
      "0,18–0,30). Chỉ để mô tả; số chính là gain_global.")
    g = pd.read_csv(RES / "e2_bank_gain_summary.csv")
    g = g[g.variant == "min20"].sort_values("alpha", ascending=False)
    md_table(pd.DataFrame({
        "α": g.alpha.map(alpha_s), "gain_global > 0": g.n_gain_global_pos.astype(str) + "/" + g.n_bank_seed.astype(str),
        "gain_own > 0": g.n_gain_own_pos.astype(str) + "/" + g.n_own_defined.astype(str),
        "CI gain_own > 0": g.n_own_ci_above_0.astype(str), "CI gain_own < 0": g.n_own_ci_below_0.astype(str),
        "Độ rộng CI (trung vị)": g.median_own_ci_width.map(num)}))
    src("e2_bank_gain_summary.csv (FedAvg 100 vòng − MLP local 100 epoch)")
    h("Theo mốc (FedAvg 100 vòng, ULB; FedAvg 300 vòng, Sparkov)", 3)
    d = f[((f.dataset == "ulb") & (f.fl == "fedavg_100")) | ((f.dataset == "sparkov") & (f.fl == "fedavg_300"))]
    d = d[d.n_own > 0].copy()
    d["o"] = d.comparator.map({c: i for i, c in enumerate(COMP_ORDER)})
    d = d.sort_values(["dataset", "o", "alpha"], ascending=[False, True, False])
    md_table(pd.DataFrame({"Dataset": d.dataset.map({"ulb": "ULB", "sparkov": "Sparkov"}), "Mốc": d.comparator.map(COMP_LABEL),
                           "α": d.alpha.map(alpha_s),
                           "gain_global > 0": d.n_gain_global_pos.astype(int).astype(str) + "/" + d.n_pairs.astype(int).astype(str),
                           "gain_own > 0": d.n_gain_own_pos.astype(int).astype(str) + "/" + d.n_own.astype(int).astype(str)}))
    src("fl_vs_local.csv")


def main():
    f = pd.read_csv(RES / "fl_vs_local.csv")
    lines.extend(["# Số liệu cho bài báo", "",
                  "> Sinh tự động bằng `python scripts/manuscript_numbers.py` từ `results/`; không sửa tay. "
                  "Mỗi bảng ghi file CSV nguồn.", "",
                  "Quy ước: ULB `min20` (trừ khi ghi khác), seed 0–4, AUPRC trên test toàn cục cố định ở vòng cuối. "
                  "Hiệu là cặp theo seed: CI 95 % t (4 bậc tự do), p t-test cặp, p Holm hiệu chỉnh qua các α trong cùng "
                  "(FL, mốc). \"cặp gain_global > 0\": số (ngân hàng, seed) trên 25. Mốc MLP local chính: 100 epoch cố "
                  "định, epoch cuối; 300 epoch là độ nhạy (khác kết luận thì dùng kết luận yếu hơn). \"Local chọn theo "
                  "validation\" (mã `local_best`) chọn MLP 100 epoch hoặc XGBoost theo val của chính ngân hàng; ở ULB "
                  "nó kém XGBoost local ở α = 100 và α = 1. Với 5 seed: viết \"không phát hiện được lợi ích có ý nghĩa "
                  "thống kê\", không viết \"không có lợi ích\".", ""])
    part_a(f)
    part_b()
    part_c(f)
    part_d()
    part_e()
    part_f(f)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"ghi {OUT.relative_to(ROOT)} ({len(lines)} dòng)")


if __name__ == "__main__":
    main()
