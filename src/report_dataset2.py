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
  results/dataset2_fl_vs_local.csv      Sparkov: FedAvg − MLP local (trần 100). Mốc FL chính = FedAvg off
                                         300 vòng (FedAvg 100 vòng chưa hội tụ); FedAvg 100 vòng (E1) ở phụ lục
  results/dataset2_clip_vs_off.csv      clip_only − off 300 vòng theo seed (cả hai dataset)
  results/dataset2_clip_frac.csv        tỉ lệ gradient mẫu gian lận/hợp lệ bị cắt ở vòng 1, 100, 300
  figures/dataset2_clip_vs_off_by_round.{pdf,png}  AUPRC theo vòng, off 300 và clip_only, alpha = 1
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
            ax.axhline(y, color=color, lw=1, ls="--", label=f"{ds}: MLP local (mốc)")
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


def fl_vs_local_sparkov():
    """Sparkov: FedAvg − MLP local trần 100 (min20), như E2/E3: hiệu cặp theo seed (FedAvg − trung bình
    5 ngân hàng), CI t 95 %; gain_global mỗi (ngân hàng, seed). Mốc FL: off 300 vòng (chính), E1 100 vòng."""
    runs = pd.read_csv(RES / "e3_sparkov_runs.csv")
    off300 = runs[(runs.dp == False) & (runs.rounds == 300) & runs.max_grad_norm.isna()]  # noqa: E712
    e1 = pd.read_csv(RES / "e1_sparkov_runs.csv")
    off100 = e1[(e1.setting == "fedavg") & (e1.variant == "min20")]
    loc = pd.read_csv(RES / "e1_sparkov_ep100_runs.csv")
    loc = loc[(loc.setting == "local") & (loc.model == "mlp") & (loc.variant == "min20")]
    rows = []
    for label, fl in (("off 300 vòng (chính)", off300), ("E1 100 vòng (phụ lục)", off100)):
        f = fl.set_index(["alpha", "seed"]).auprc
        for al in (100.0, 1.0, 0.1):
            g = loc[loc.alpha == al]
            per_seed = g.groupby("seed").auprc.mean()
            fa = f.loc[al].reindex(per_seed.index)
            m, lo, hi = t_ci(fa - per_seed)
            gain = fa.reindex(g.seed).to_numpy() - g.auprc.to_numpy()
            rows.append({"fl": label, "alpha": al, "fedavg": fa.mean(), "fedavg_std": fa.std(),
                         "local_mlp": per_seed.mean(), "diff": m, "ci_low": lo, "ci_high": hi,
                         "seeds_won": int((fa > per_seed).sum()), "n_gain_global_pos": int((gain > 0).sum()),
                         "n_pairs": len(gain), "min_gain_global": gain.min(),
                         "median_gain_global": float(np.median(gain))})
    return pd.DataFrame(rows)


def modes_of(p):
    return pd.read_csv(RES / f"{p}_collapse.csv", dtype={"mode": str})[["run_id", "alpha", "seed", "mode", "auprc"]]


def clip_vs_off():
    rows = []
    for ds, (p, _) in DATASETS.items():
        c = modes_of(p)
        for al in ALPHAS:
            w = c[c.alpha == al].pivot_table(index="seed", columns="mode", values="auprc")
            d = w.clip_only - w.off_same_cfg
            m, lo, hi = t_ci(d)
            rows += [{"dataset": ds, "alpha": al, "seed": sd, "off300": w.off_same_cfg[sd],
                      "clip_only": w.clip_only[sd], "diff": d[sd]} for sd in w.index]
            rows.append({"dataset": ds, "alpha": al, "seed": "mean", "off300": w.off_same_cfg.mean(),
                         "clip_only": w.clip_only.mean(), "diff": m, "ci_low": lo, "ci_high": hi,
                         "n_clip_higher": int((d > 0).sum())})
    return pd.DataFrame(rows)


def clip_frac(rounds=(1, 100, 300)):
    """Tỉ lệ gradient từng mẫu có chuẩn > C (gộp 5 ngân hàng), mean ± std qua seed, như E3."""
    rows = []
    for ds, (p, _) in DATASETS.items():
        c = pd.read_csv(RES / f"{p}_clip.csv")
        c = c[c["round"].isin(rounds)].merge(modes_of(p), on="run_id")
        c = c[c.alpha.isin(ALPHAS) & c["mode"].isin(["clip_only"] + EPS)]
        g = c.groupby(["alpha", "mode", "round", "seed"])[["n_fraud", "n_fraud_clipped", "n_legit", "n_legit_clipped"]].sum()
        g["fraud"], g["legit"] = g.n_fraud_clipped / g.n_fraud, g.n_legit_clipped / g.n_legit
        a = g.groupby(["alpha", "mode", "round"])[["fraud", "legit"]].agg(["mean", "std"])
        a.columns = [f"{x}_{y}" for x, y in a.columns]
        rows.append(a.reset_index().assign(dataset=ds))
    order = {m: i for i, m in enumerate(["clip_only"] + EPS)}
    return pd.concat(rows).sort_values(["dataset", "alpha", "mode", "round"], ascending=[False, False, True, True],
                                       key=lambda x: x.map(order) if x.name == "mode" else x)


def by_round_figure():
    """AUPRC test toàn cục theo vòng, off 300 và clip_only, alpha = 1, hai dataset: đường mảnh = từng
    seed, đường đậm = trung bình."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    mode_style = {"off_same_cfg": ("off 300 vòng", "#257de0"), "clip_only": ("clip_only (C = 3)", "#f47230")}
    for ax, (ds, (p, _)) in zip(axes, DATASETS.items()):
        h = pd.read_csv(RES / f"{p}_history.csv").merge(modes_of(p).drop(columns="auprc"), on=["run_id", "seed"])
        h = h[(h.alpha == 1.0) & h["mode"].isin(mode_style)]
        for mode, (label, color) in mode_style.items():
            g = h[h["mode"] == mode]
            for _, gs in g.groupby("seed"):
                ax.plot(gs["round"], gs.test_auprc, color=color, lw=0.6, alpha=0.35)
            m = g.groupby("round").test_auprc.mean()
            ax.plot(m.index, m.values, color=color, lw=2, label=label)
        style(ax)
        ax.set_title(f"{ds}, α = 1, min20", fontsize=10, color=INK)
        ax.set_xlabel("vòng", color=INK)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("AUPRC test toàn cục", color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"dataset2_clip_vs_off_by_round.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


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
    cv = clip_vs_off()
    cv.to_csv(RES / "dataset2_clip_vs_off.csv", index=False)
    print("\nclip_only − off 300 vòng theo seed\n" + cv.round(4).to_string(index=False))
    cf = clip_frac()
    cf.to_csv(RES / "dataset2_clip_frac.csv", index=False)
    print("\nTỉ lệ gradient bị cắt\n" + cf.round(4).to_string(index=False))
    by_round_figure()
    fv = fl_vs_local_sparkov()
    fv.to_csv(RES / "dataset2_fl_vs_local.csv", index=False)
    print("\nSparkov: FedAvg − MLP local (trần 100)\n" + fv.round(4).to_string(index=False))
    d = alpha100_diag()
    d.to_csv(RES / "e3_sparkov_alpha100_diag.csv", index=False)
    print("\nChẩn đoán alpha = 100, off 300 vòng\n" + d.round(4).to_string(index=False))
    print("mean:", d.drop(columns="seed").mean().round(4).to_dict())


if __name__ == "__main__":
    main()
