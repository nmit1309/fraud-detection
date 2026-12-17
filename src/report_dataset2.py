"""Dataset 2: so E3 trên ULB (e3_v2) với Sparkov (e3_sparkov). Chạy sau report_e3.py cho cả hai config:
    python src/report_e3.py
    python src/report_e3.py --config configs/e3_sparkov.yaml
    python src/report_dataset2.py

Ghi:
  figures/dataset2_eps_auprc.{pdf,png}   ε – AUPRC, hai dataset trên cùng hình (mỗi alpha một ô)
  results/dataset2_eps_auprc.csv         số trên hình
  results/dataset2_gain_counts.csv       số cặp (ngân hàng, seed) có gain_global > 0 ở mỗi mode
  results/dataset2_clip_noise.csv        chi phí cắt (off300 − clip_only) và nhiễu (clip_only − ε),
                                         hiệu cặp theo seed, CI 95 % t (4 bậc tự do)
  results/e3_sparkov_alpha100_diag.csv   chẩn đoán: off 300 vòng ở alpha = 100 tại vòng 100/200/300
Chỉ so các mode có ở cả hai dataset (Sparkov bỏ ε = 0.5). Mọi số là mô hình VÒNG CUỐI.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from data import ROOT  # noqa: E402
from report_e2 import INK, MUTED, style  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
# (tiền tố E3, file mốc MLP local): Sparkov dùng MLP trần 100 epoch (configs/e1_sparkov_ep100.yaml)
DATASETS = {"ULB": ("e3_v2", "e1_runs.csv"), "Sparkov": ("e3_sparkov", "e1_sparkov_ep100_runs.csv")}
# hai slot đầu của bảng màu phân loại đã kiểm định (dataviz); marker khác nhau để không chỉ dựa vào màu
STYLE = {"ULB": ("#257de0", "o"), "Sparkov": ("#f47230", "s")}
EPS = ["8", "4", "2", "1"]
MODES = ["off_same_cfg", "clip_only"] + EPS
ALPHAS = [1.0, 0.1]
X = {"clip_only": 16.0, "off_same_cfg": 32.0}


def xpos(mode):
    return X.get(mode) or float(mode)


def t_ci(d):
    d = np.asarray(d, dtype=float)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


def eps_table():
    rows = []
    for ds, (p, e1) in DATASETS.items():
        sm = pd.read_csv(RES / f"{p}_summary.csv", dtype={"mode": str})
        sm = sm[sm.alpha.isin(ALPHAS) & sm["mode"].isin(MODES)]
        loc = pd.read_csv(RES / e1)  # chỉ dùng MLP local: main_runs không cần
        loc = loc[(loc.setting == "local") & (loc.model == "mlp") & (loc.variant == "min20")]
        loc = loc.groupby(["alpha", "seed"]).auprc.mean().groupby("alpha").mean()
        for r in sm.itertuples():
            rows.append({"dataset": ds, "alpha": r.alpha, "mode": r.mode, "n_runs": r.n_runs,
                         "n_collapsed": r.n_collapsed, "auprc_mean": r.auprc_mean,
                         "auprc_std": r.auprc_std, "local_mlp_mean": loc[r.alpha]})
    return pd.DataFrame(rows)


def eps_figure(t):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, al in zip(axes, ALPHAS):
        for ds, (color, marker) in STYLE.items():
            d = t[(t.dataset == ds) & (t.alpha == al)].copy()
            d["x"] = d["mode"].map(xpos)
            d = d.sort_values("x")
            e, edge = d[d.x < 11], d[d.x >= 11]
            ax.errorbar(e.x, e.auprc_mean, yerr=e.auprc_std, color=color, lw=2, marker=marker, ms=5,
                        capsize=3, label=f"{ds}: FedAvg + DP")
            ax.errorbar(edge.x, edge.auprc_mean, yerr=edge.auprc_std, color=color, lw=1, ls=":",
                        marker=marker, ms=5, capsize=3, mfc="white")
            y = d.local_mlp_mean.iloc[0]
            ax.axhline(y, color=color, lw=1, ls="--")
            ax.annotate(f"MLP local {ds}", (0.75, y), xytext=(0, 3), textcoords="offset points",
                        fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["1", "2", "4", "8", "clip\nonly", "off\n300"])
        ax.minorticks_off()
        ax.axvline(11.3, color=MUTED, lw=0.6, ls=":")
        ax.set_xlim(0.7, 44)
        ax.set_ylim(0, 1)
        style(ax)
        ax.set_title(f"α = {al:g}, min20", fontsize=10, color=INK)
        ax.set_xlabel("ε (mỗi ngân hàng, δ = 1e-6)", color=INK)
    axes[0].set_ylabel("AUPRC test toàn cục (vòng cuối)", color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("E3: cấu hình v2 (300 vòng, C = 3, lr = 1e-3, batch 512), mean ± std qua 5 seed",
                 fontsize=10, color=INK)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"dataset2_eps_auprc.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def gain_counts():
    rows = []
    for ds, (p, _) in DATASETS.items():
        v = pd.read_csv(RES / f"{p}_vs_local.csv", dtype={"mode": str})
        v = v[v.alpha.isin(ALPHAS) & v["mode"].isin(["off"] + MODES)]
        rows.append(v.assign(dataset=ds))
    order = {m: i for i, m in enumerate(["off"] + MODES)}
    out = pd.concat(rows)[["dataset", "alpha", "mode", "n_gain_global_pos", "n_pairs", "diff_mean",
                           "ci_low", "ci_high", "wins"]]
    return out.sort_values(["alpha", "mode", "dataset"], ascending=[False, True, False],
                           key=lambda s: s.map(order) if s.name == "mode" else s)


def clip_noise():
    """Chi phí cắt = off300 − clip_only; chi phí nhiễu = clip_only − ε (cùng 300 vòng, cùng C, lr)."""
    rows = []
    for ds, (p, _) in DATASETS.items():
        c = pd.read_csv(RES / f"{p}_collapse.csv", dtype={"mode": str})
        for al in ALPHAS:
            w = c[c.alpha == al].pivot_table(index="seed", columns="mode", values="auprc")
            pairs = [("off_same_cfg", "clip_only", "cắt")] + [("clip_only", e, "nhiễu") for e in EPS]
            for hi, lo, kind in pairs:
                m, lo_ci, hi_ci = t_ci(w[hi] - w[lo])
                rows.append({"dataset": ds, "alpha": al, "cost": kind, "from": hi, "to": lo,
                             "n_seed": len(w), "diff_mean": m, "ci_low": lo_ci, "ci_high": hi_ci})
    return pd.DataFrame(rows)


def alpha100_diag():
    """Off 300 vòng ở alpha = 100 (chỉ để chẩn đoán): AUPRC test toàn cục tại vòng 100, 200, 300,
    so với MLP tập trung bản dừng sớm của E1 Sparkov, trần 100 epoch (chính) và trần 30 (phụ lục)."""
    runs = pd.read_csv(RES / "e3_sparkov_runs.csv")
    ids = runs[(runs.alpha == 100) & (runs.rounds == 300) & (runs.dp == False)].run_id  # noqa: E712
    h = pd.read_csv(RES / "e3_sparkov_history.csv")
    h = h[h.run_id.isin(ids) & h["round"].isin([100, 200, 300])]
    t = h.pivot_table(index="seed", columns="round", values="test_auprc")
    for col, f in (("central_mlp", "e1_sparkov_ep100_runs.csv"), ("central_mlp_cap30", "e1_sparkov_runs.csv")):
        e1 = pd.read_csv(RES / f)
        cen = e1[(e1.setting == "central") & (e1.model == "mlp") & (e1.variant == "min20") & (e1.alpha == 100)]
        t[col] = cen.set_index("seed").auprc
    t["gap_300"] = t[300] - t["central_mlp"]
    return t.reset_index()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    t = eps_table()
    t.to_csv(RES / "dataset2_eps_auprc.csv", index=False)
    eps_figure(t)
    print("ε – AUPRC\n" + t.round(4).to_string(index=False))
    g = gain_counts()
    g.to_csv(RES / "dataset2_gain_counts.csv", index=False)
    print("\nSố cặp (ngân hàng, seed) có gain_global > 0\n" + g.round(4).to_string(index=False))
    cn = clip_noise()
    cn.to_csv(RES / "dataset2_clip_noise.csv", index=False)
    print("\nChi phí cắt và nhiễu (hiệu cặp theo seed)\n" + cn.round(4).to_string(index=False))
    d = alpha100_diag()
    d.to_csv(RES / "e3_sparkov_alpha100_diag.csv", index=False)
    print("\nChẩn đoán alpha = 100, off 300 vòng\n" + d.round(4).to_string(index=False))
    print("mean:", d.drop(columns="seed").mean().round(4).to_dict())


if __name__ == "__main__":
    main()
