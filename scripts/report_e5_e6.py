"""Tái tạo các bảng và hình trong docs/E5_E6_REPORT.md. Chỉ đọc CSV, không train.

    python scripts/report_e5_e6.py                        # mốc local chính: MLP local 100 epoch
    python scripts/report_e5_e6.py --baseline earlystop   # mốc cũ (dừng sớm): phải ra đúng số cũ

Ghi: results/e5_value_by_size.csv, e5_surplus.csv, e5_decomposition.csv, e6_k0_by_eps{hậu tố}.csv
và figures/e5_shapley.pdf/.png. Các kiểm tra (assert) dừng chương trình nếu số lệch.
Giá trị liên minh, Shapley, Gini (E5) KHÔNG phụ thuộc mốc local; chỉ các tương quan với gain_global, v({i}) −
MLP local và bảng E6 k = 0 đổi theo mốc. Mốc chính (từ 23/12/2026) = MLP local 100 epoch (e2_bank_gain.csv,
e3_v2_bank_gain.csv); --baseline earlystop đọc e2_bank_gain_earlystop.csv, e3_v2_bank_gain_earlystop.csv.
Với mốc chính, ghi thêm results/e5_gain_correlation.csv: tương quan hạng (trong seed, trung bình 5 seed) của
Shapley và leave-one-out với gain_global (FedAvg E1 − mốc local, test toàn cục) cho MỌI mốc trong
results/local_baseline_by_bank.csv (trước/sau và độ nhạy).
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shapley import shapley  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
N = 5
ALL = frozenset(range(N))
ALPHAS = [100.0, 1.0, 0.1]
SUFFIX = {"ep100": "", "earlystop": "_earlystop"}   # mốc local -> hậu tố e2_bank_gain / e3_v2_bank_gain / e6_k0
# cột của local_baseline_by_bank.csv cho bảng tương quan theo mốc (trước/sau và độ nhạy)
CORR_BASELINES = {"earlystop": "mlp_earlystop_global", "ep100": "mlp_ep100_global", "ep300": "mlp_ep300_global",
                  "xgb_local": "xgboost_global", "local_best": "local_best_global", "e5_single": "e5_single_global"}


def load():
    c = pd.read_csv(RES / "e5_coalitions.csv", dtype={"banks": str}, keep_default_na=False)
    c = c[c.variant == "min20"].assign(v=lambda x: pd.to_numeric(x.final_round_auprc))
    val = {}
    for (al, sd), g in c.groupby(["alpha", "seed"]):
        val[(al, sd)] = {frozenset(int(x) for x in b.split("|")) if b else frozenset(): x
                         for b, x in zip(g.banks, g.v)}
    return val


def spearman_mean(df, a, b):
    """Tương quan hạng trong từng seed rồi trung bình qua seed."""
    return float(np.mean([g[a].rank().corr(g[b].rank()) for _, g in df.groupby("seed")]))


def gain_correlations(r, e1):
    """Tương quan của Shapley / leave-one-out với gain_global = AUPRC FedAvg E1 (vòng cuối, test toàn cục) − AUPRC
    mốc local của ngân hàng, cho mọi mốc có trong local_baseline_by_bank.csv."""
    bb = pd.read_csv(RES / "local_baseline_by_bank.csv")
    bb = bb[(bb.dataset == "ulb") & (bb.variant == "min20")]
    rows = []
    for name, col in CORR_BASELINES.items():
        if col not in bb:
            continue
        z = r.merge(bb[["alpha", "seed", "bank_id", col]], on=["alpha", "seed", "bank_id"])
        z["gain_global"] = [e1[(a, s)] for a, s in zip(z.alpha, z.seed)] - z[col]
        for al, g in z.groupby("alpha"):
            if g[col].isna().any():
                continue
            rows.append({"baseline": name, "alpha": al, "n_pairs": len(g),
                         "rho_shapley_gain": spearman_mean(g, "shapley", "gain_global"),
                         "rho_loo_gain": spearman_mean(g, "loo", "gain_global"),
                         "n_gain_global_pos": int((g.gain_global > 0).sum()),
                         "local_mean": g[col].mean(), "vsingle_minus_local": (g.v_single - g[col]).mean()})
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=list(SUFFIX), default="ep100")
    a = ap.parse_args()
    sfx = SUFFIX[a.baseline]
    print(f"Mốc local: {a.baseline}")
    val = load()
    keys = sorted(val)
    assert len(keys) == 15 and all(len(val[k]) == 32 for k in keys), "cần 15 ô x 32 liên minh"
    sh = pd.read_csv(RES / "e5_shapley.csv")
    info = pd.read_csv(RES / "e5_bank_info.csv").drop(columns="run_id")
    e2 = pd.read_csv(RES / f"e2_bank_gain{sfx}.csv")
    e2 = e2[e2.variant == "min20"]

    # ---- kiểm tra chéo
    diff = 0.0
    for (al, sd), v in val.items():
        phi = shapley(list(range(N)), v.__getitem__)
        ref = sh[(sh.alpha == al) & (sh.seed == sd)].set_index("bank_id").shapley
        diff = max(diff, max(abs(phi[i] - ref[i]) for i in range(N)))
    e1_all = pd.read_csv(RES / "e1_runs.csv")
    e1_all = e1_all[(e1_all.setting == "fedavg") & (e1_all.variant == "min20")].set_index(["alpha", "seed"])
    e1 = e1_all.final_round_auprc
    d_e1 = max(abs(val[k][ALL] - e1[k]) for k in keys)
    m = info.merge(e2[["alpha", "seed", "bank_id", "n_train"]], on=["alpha", "seed", "bank_id"], suffixes=("", "_e2"))
    assert len(m) == 75 and (m.n_train == m.n_train_e2).all(), "n_train E5 khác E2"
    print(f"Kiểm tra: Shapley tính lại lệch tối đa {diff:.1e}; v(N) so với FedAvg E1 lệch tối đa {d_e1:.1e}; "
          "n_train khớp E2 ở 75/75 dòng.")
    assert diff < 1e-9 and d_e1 < 1e-6

    # ---- v(S) theo kích thước liên minh
    rows = []
    for al in ALPHAS:
        for k in range(1, N + 1):
            x = [val[(al, sd)][frozenset(S)] for sd in range(5) for S in combinations(range(N), k)]
            rows.append({"alpha": al, "size": k, "mean": np.mean(x), "std": np.std(x, ddof=1), "n": len(x)})
    by_size = pd.DataFrame(rows)
    by_size.to_csv(RES / "e5_value_by_size.csv", index=False)
    print("\nv(S) theo kích thước (mean ± std):")
    print(by_size.assign(t=lambda d: d["mean"].map("{:.3f}".format) + " ± " + d["std"].map("{:.3f}".format))
          .pivot(index="alpha", columns="size", values="t").loc[ALPHAS].to_string())
    v_empty = val[(1.0, 0)][frozenset()]
    print(f"v(rỗng) = {v_empty:.4f}")

    # ---- lợi ích do hợp tác
    rows = []
    for (al, sd), v in val.items():
        singles = [v[frozenset([i])] for i in range(N)]
        rows.append({"alpha": al, "seed": sd, "v_all": v[ALL], "best_single": max(singles),
                     "mean_single": np.mean(singles), "sur_best": v[ALL] - max(singles),
                     "sur_mean": v[ALL] - np.mean(singles)})
    sur = pd.DataFrame(rows)
    sur.to_csv(RES / "e5_surplus.csv", index=False)
    t = sur.groupby("alpha").agg(v_all=("v_all", "mean"), v_all_sd=("v_all", "std"),
                                 sb=("sur_best", "mean"), sb_sd=("sur_best", "std"),
                                 sb_pos=("sur_best", lambda x: int((x > 0).sum())),
                                 sm=("sur_mean", "mean"), sm_sd=("sur_mean", "std"),
                                 sm_pos=("sur_mean", lambda x: int((x > 0).sum()))).loc[ALPHAS]
    print("\nLợi ích hợp tác (v(N) − v({i}) tốt nhất / trung bình):")
    print(t.round(3).to_string())
    s0 = sur[(sur.alpha == 0.1) & (sur.seed == 0)].iloc[0]
    print(f"α = 0,1 seed 0: ngân hàng tốt nhất tự train {s0.best_single:.3f}, cả 5 ngân hàng {s0.v_all:.3f}; "
          f"bỏ seed 0 thì hiệu trung bình {sur[(sur.alpha == 0.1) & (sur.seed > 0)].sur_best.mean():+.3f} "
          f"({int((sur[(sur.alpha == 0.1) & (sur.seed > 0)].sur_best > 0).sum())}/4 seed > 0)")

    # ---- Shapley: phân rã hạng tử "vào đầu tiên", đóng góp biên, leave-one-out
    r = sh.merge(info, on=["alpha", "variant", "seed", "bank_id"], suffixes=("", "_info"))
    r["v_single"] = [val[(a, s)][frozenset([b])] for a, s, b in zip(r.alpha, r.seed, r.bank_id)]
    r["loo"] = [val[(a, s)][ALL] - val[(a, s)][ALL - {b}] for a, s, b in zip(r.alpha, r.seed, r.bank_id)]
    r["term_first"] = (r.v_single - r.v_empty) / N
    r["total"] = r.v_all - r.v_empty
    r["share_shapley"] = r.shapley / r.total
    r["share_size"] = r.n_train / r.groupby(["alpha", "seed"]).n_train.transform("sum")
    r["by_size"] = r.share_size * r.total
    r["equal"] = r.total / N
    dec = r.groupby("alpha").apply(lambda g: pd.Series({
        "shapley_mean": g.shapley.mean(), "term_first_mean": g.term_first.mean(),
        "term_first_share": g.term_first.mean() / g.shapley.mean(),
        "rho_shapley_vsingle": spearman_mean(g, "shapley", "v_single")}), include_groups=False).loc[ALPHAS]
    dec.to_csv(RES / "e5_decomposition.csv")
    print("\nPhân rã Shapley:")
    print(dec.round(3).to_string())

    neg = []
    for al in ALPHAS:
        marg = [v[frozenset(C) | {i}] - v[frozenset(C)] for (a, s), v in val.items() if a == al
                for i in range(N) for k in range(1, N) for C in combinations([j for j in range(N) if j != i], k)]
        g = r[r.alpha == al]
        neg.append({"alpha": al, "n_marginal": len(marg), "share_negative": np.mean(np.array(marg) < 0),
                    "n_remove_raises": int((g.loo < 0).sum()), "loo_min": g.loo.min(), "loo_max": g.loo.max()})
    print("\nĐóng góp biên âm:")
    print(pd.DataFrame(neg).round(3).to_string(index=False))

    row = r.loc[r.shapley.idxmin()]
    g = r[(r.alpha == row.alpha) & (r.seed == row.seed)].merge(
        e2[["alpha", "seed", "bank_id", "gain_global"]], on=["alpha", "seed", "bank_id"])
    print(f"\nShapley âm duy nhất: α = {row.alpha:g}, seed = {int(row.seed)}")
    print(g[["bank_id", "n_train", "n_fraud_train", "v_single", "shapley", "equal", "by_size", "loo",
         "gain_global"]].round(3).to_string(index=False))

    # ---- đóng góp so với lợi ích nhận được (E2) và so với MLP local (E1)
    z = r.merge(e2[["alpha", "seed", "bank_id", "gain_global", "local_auprc_global"]],
                on=["alpha", "seed", "bank_id"])
    rows = [{"alpha": al, "rho_shapley_gain": spearman_mean(g, "shapley", "gain_global"),
             "rho_loo_gain": spearman_mean(g, "loo", "gain_global"),
             "rho_vsingle_local": spearman_mean(g, "v_single", "local_auprc_global"),
             "vsingle_minus_local": (g.v_single - g.local_auprc_global).mean()}
            for al, g in z.groupby("alpha")]
    print("\nĐóng góp và lợi ích:")
    print(pd.DataFrame(rows).set_index("alpha").loc[ALPHAS].round(3).to_string())
    if a.baseline == "ep100" and (RES / "local_baseline_by_bank.csv").exists():
        gc = gain_correlations(r, e1_all.auprc)
        # gain_global tính lại từ E1 + local_baseline_by_bank phải trùng e2_bank_gain của mốc chính và mốc cũ
        for name in SUFFIX:
            e2b = pd.read_csv(RES / f"e2_bank_gain{SUFFIX[name]}.csv")
            e2b = e2b[e2b.variant == "min20"].groupby("alpha").gain_global.apply(lambda x: int((x > 0).sum()))
            got = gc[gc.baseline == name].set_index("alpha").n_gain_global_pos
            assert (got.reindex(e2b.index) == e2b).all(), f"số cặp gain_global > 0 lệch e2_bank_gain ({name})"
        gc.to_csv(RES / "e5_gain_correlation.csv", index=False)
        print("\nTương quan với gain_global theo mốc local (e5_gain_correlation.csv; earlystop = trước, ep100 = sau):")
        print(gc.round(3).to_string(index=False))

    print("\nTỉ trọng mỗi ngân hàng (min–max trên 25 cặp) và |Shapley − quy tắc khác| trung bình (đơn vị AUPRC):")
    for al in ALPHAS:
        g = r[r.alpha == al]
        print(f"α = {al:g}: theo kích thước {100 * g.share_size.min():.1f}–{100 * g.share_size.max():.1f} %, "
              f"Shapley {100 * g.share_shapley.min():.1f}–{100 * g.share_shapley.max():.1f} %, "
              f"|Shapley − đều| {np.mean(abs(g.shapley - g.equal)):.3f}, "
              f"|Shapley − kích thước| {np.mean(abs(g.shapley - g.by_size)):.3f}")

    # ---- E6 ở k = 0
    e3 = pd.read_csv(RES / f"e3_v2_bank_gain{sfx}.csv")
    e3["mode"] = e3["mode"].astype(str)
    cols = {"0.5": "0.5", "1": "1", "2": "2", "4": "4", "8": "8", "off_same_cfg": "inf"}
    k0 = (e3[e3["mode"].isin(cols)].assign(eps=lambda d: d["mode"].map(cols))
          .groupby(["alpha", "eps"]).gain_global.agg(lambda x: int((x > 0).sum())).unstack()[list(cols.values())])
    k0.to_csv(RES / f"e6_k0_by_eps{sfx}.csv")
    print("\nE6, k = 0: số cặp có gain_global > 0 (tối đa 25):")
    print(k0.to_string())
    if "gain_own" in e3:  # mô tả: test riêng rất nhiễu; bỏ ngân hàng không có gian lận trong test riêng
        ko = (e3[e3["mode"].isin(cols)].dropna(subset=["gain_own"]).assign(eps=lambda d: d["mode"].map(cols))
              .groupby(["alpha", "eps"]).gain_own.agg(lambda x: f"{int((x > 0).sum())}/{len(x)}").unstack()[list(cols.values())])
        ko.to_csv(RES / f"e6_k0_by_eps_own{sfx}.csv")
        print("Cùng bảng với gain_own (test riêng, chỉ mô tả; số cặp > 0 / số cặp có gian lận trong test riêng):")
        print(ko.to_string())
    w = e3[e3["mode"] == "8"].merge(
    info[["alpha", "seed", "bank_id", "n_fraud_train"]],
    on=["alpha", "seed", "bank_id"],
    suffixes=("", "_e5"),
)
    print("Ở ε = 8, số ca gian lận trong train (trung vị) của cặp tham gia / không tham gia:")
    for al, g in w.groupby("alpha"):
        print(f"  α = {al:g}: {g[g.gain_global > 0].n_fraud_train.median():g} / "
              f"{g[g.gain_global <= 0].n_fraud_train.median():g}")

    # ---- hình
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for al in ALPHAS:
        d = by_size[by_size.alpha == al]
        ax[0].errorbar(d["size"], d["mean"], yerr=d["std"], marker="o", capsize=3, label=f"α = {al:g}")
    ax[0].set(xlabel="số ngân hàng trong liên minh |S|", ylabel="v(S) = AUPRC test toàn cục", xticks=range(1, 6))
    ax[0].legend()
    for al in ALPHAS:
        d = r[r.alpha == al]
        ax[1].scatter(d.share_size, d.share_shapley, s=18, alpha=0.7, label=f"α = {al:g}")
    xs = np.logspace(np.log10(r.share_size.min()), 0, 50)
    ax[1].plot(xs, xs, "k--", lw=1, label="chia theo kích thước")
    ax[1].axhline(1 / N, color="gray", lw=1, label="chia đều (1/5)")
    ax[1].set(xscale="log", xlabel="tỉ trọng dữ liệu train của ngân hàng", ylabel="tỉ trọng Shapley")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "e5_shapley.pdf")
    fig.savefig(FIG / "e5_shapley.png", dpi=150)
    print("\nĐã ghi các file e5_*.csv, e6_k0_by_eps.csv và hình e5_shapley.")


if __name__ == "__main__":
    main()
