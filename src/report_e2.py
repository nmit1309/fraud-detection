"""Bảng và hình của E2. Chạy sau run_e2.py:  python src/report_e2.py

Hình: figures/e2_convergence, e2_bank_gain, e2_drift (.pdf + .png).
Bảng: results/e2_*_summary.csv, docs/E2_REPORT.md dùng các số in ra ở đây.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data import ROOT  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
ALPHAS = [100.0, 1.0, 0.1]
VARIANTS = ["min20", "pure"]
# palette phân loại đã kiểm định (dataviz), thứ tự cố định theo alpha
COLOR = {100.0: "#257de0", 1.0: "#f47230", 0.1: "#00b894"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fedavg_e1() -> pd.DataFrame:
    r = pd.read_csv(RES / "e1_runs.csv")
    return r[r.setting == "fedavg"]


def end_labels(ax, ends, gap=0.06):
    """Nhãn ở cuối đường, dãn theo chiều dọc để không chồng nhau (gap = tỉ lệ trục y)."""
    lo, hi = ax.get_ylim()
    step, prev = gap * (hi - lo), None
    for y, x, text in sorted(ends):
        y = y if prev is None else max(y, prev + step)
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK, annotation_clip=False)
        prev = y


def band_plot(df, value, ylabel, name, title, legend_loc="lower right"):
    """Một panel mỗi variant; mỗi alpha một đường mean qua seed, dải ± std, nhãn ở cuối đường."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    table = []
    for ax, v in zip(axes, VARIANTS):
        ends = []
        for al in ALPHAS:
            d = df[(df.variant == v) & (df.alpha == al)]
            g = d.groupby("round")[value].agg(["mean", "std", "count"])
            table.append(g.assign(variant=v, alpha=al).reset_index())
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                            color=COLOR[al], alpha=0.15, lw=0)
            ax.plot(g.index, g["mean"], color=COLOR[al], lw=2, label=f"α = {al:g}")
            ends.append((g["mean"].iloc[-1], g.index[-1], f"α={al:g}"))
        style(ax)
        end_labels(ax, ends)
        ax.set_title(f"{v}" + (" (chính)" if v == "min20" else " (phụ lục)"), color=INK,
                     fontsize=10)
        ax.set_xlabel("Vòng", color=INK)
    axes[0].set_ylabel(ylabel, color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc=legend_loc)
    fig.suptitle(title, fontsize=11, color=INK)
    save(fig, name)
    return pd.concat(table)


def convergence():
    runs = fedavg_e1()[["run_id", "alpha", "variant"]]
    h = pd.read_csv(RES / "e1_history.csv").merge(runs, on="run_id")
    t = band_plot(h, "test_auprc", "AUPRC (test toàn cục)", "e2_convergence",
                  "FedAvg: AUPRC theo vòng, mean ± std qua 5 seed")
    t.to_csv(RES / "e2_convergence_table.csv", index=False)


def drift():
    d = pd.read_csv(RES / "e2_drift.csv")
    d = d[d.setting == "fedavg"]
    t = band_plot(d, "drift", "mean ||wᵢ − w|| / ||w||", "e2_drift",
                  "FedAvg: độ lệch client theo vòng, mean ± std qua 5 seed",
                  legend_loc="upper right")
    t.to_csv(RES / "e2_drift_table.csv", index=False)
    last = d[d["round"] > d["round"].max() - 10]  # 10 vòng cuối
    s = (d.groupby(["variant", "alpha"]).drift.mean().rename("drift_mean_all_rounds").to_frame()
         .join(last.groupby(["variant", "alpha"]).drift.mean().rename("drift_mean_last10")))
    print("\nĐộ lệch client (FedAvg, mean qua seed)\n" + s.round(4).to_string())
    return s


def bank_gain():
    g = pd.read_csv(RES / "e2_bank_gain.csv")
    rows = []
    for (v, al), d in g.groupby(["variant", "alpha"], sort=False):
        own = d.dropna(subset=["gain_own"])
        rows.append({"variant": v, "alpha": al, "n_bank_seed": len(d),
                     "n_gain_global_pos": int((d.gain_global > 0).sum()),
                     "min_gain_global": d.gain_global.min(),
                     "median_gain_global": d.gain_global.median(),
                     "mean_gain_global": d.gain_global.mean(),
                     "n_own_defined": len(own),
                     "n_own_ci_above_0": int((own.gain_own_ci_low > 0).sum()),
                     "n_own_ci_below_0": int((own.gain_own_ci_high < 0).sum()),
                     "median_own_ci_width": (own.gain_own_ci_high - own.gain_own_ci_low).median()})
    s = pd.DataFrame(rows).sort_values(["variant", "alpha"], ascending=[True, False])
    s.to_csv(RES / "e2_bank_gain_summary.csv", index=False)
    print("\nLợi ích theo ngân hàng (25 cặp ngân hàng x seed mỗi ô)\n" + s.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, v in zip(axes, VARIANTS):
        for al in ALPHAS:
            d = g[(g.variant == v) & (g.alpha == al)]
            ax.scatter(d.n_fraud_train + 1, d.gain_global, s=36, color=COLOR[al],
                       edgecolor="white", lw=1, label=f"α = {al:g}", zorder=3)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
        ax.minorticks_off()
        style(ax)
        ax.set_title(f"{v}" + (" (chính)" if v == "min20" else " (phụ lục)"), color=INK,
                     fontsize=10)
        ax.set_xlabel("Số ca gian lận trong train của ngân hàng + 1 (log)", color=INK)
    axes[0].set_ylabel("gain_global = AUPRC FedAvg − AUPRC local", color=INK)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Lợi ích của FedAvg cho từng ngân hàng (mỗi điểm = 1 ngân hàng × 1 seed)",
                 fontsize=11, color=INK)
    save(fig, "e2_bank_gain")
    return s


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    convergence()
    drift()
    bank_gain()


if __name__ == "__main__":
    main()
