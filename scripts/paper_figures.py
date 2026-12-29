"""Vẽ mọi hình của bài báo bằng một style, chỉ đọc results/, không train.

    $env:PYTHONIOENCODING = "utf-8"
    python scripts/paper_figures.py                 # mọi hình
    python scripts/paper_figures.py e6_free_rider   # một hình

Ghi paper/figures/{tên}.pdf (đưa vào LaTeX) và .png (xem nhanh). Khổ, màu, cỡ chữ: src/paper_style.py.
Quy ước như trong docs/: ULB min20, seed 0-4, mô hình vòng cuối, AUPRC trên test toàn cục.
"""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_style import (ALPHA, BANK_COLORS, COL1, COL2, DATASET, GRID, GROUP, GROUP_LABEL, INK,  # noqa: E402
                         MUTED, alpha_label, apply_style, clean, panel, plt, save_fig, vn)

RES = ROOT / "results"
ALPHAS = [100.0, 1.0, 0.1]
DP_ALPHAS = [1.0, 0.1]                      # E3, E4, E6 không có alpha = 100
K_RAMP, EPS_RAMP = plt.get_cmap("Blues"), plt.get_cmap("Greys")
FIGURES = {}


def figure(f):
    FIGURES[f.__name__] = f
    return f


def dodge(i, n, width):
    """Lệch ngang/dọc của nhóm thứ i trong n nhóm, để các thanh sai số không đè nhau."""
    return (i - (n - 1) / 2) * width


# ---------------------------------------------------------------- phân chia dữ liệu
def partition_stats(variant):
    """Từng ngân hàng ở seed 0 (train + val + test, không tính test toàn cục)."""
    d = pd.read_csv(RES / "partition_bank_stats.csv")
    return d[(d.variant == variant) & (d.seed == 0)].set_index(["alpha", "bank_id"])


def partition_class_share(variant):
    """Mỗi ngân hàng giữ bao nhiêu phần trăm giao dịch hợp lệ và ca gian lận."""
    d = partition_stats(variant)
    fig, ax = plt.subplots(figsize=(COL1, 1.95))
    ticks = []
    for i, a in enumerate(ALPHAS):
        for j, (lab, col) in enumerate([("Hợp lệ", "share_of_normal_pct"), ("Gian lận", "share_of_fraud_pct")]):
            y, left = 2.55 * i + j, 0.0
            for b, w in d.loc[a][col].items():
                ax.barh(y, w, left=left, height=0.8, color=BANK_COLORS[b], edgecolor="white", lw=0.8)
                if w > 11:
                    ax.text(left + w / 2, y, f"{w:.0f} %", ha="center", va="center", fontsize=7, color="white" if b < 2 else INK)
                left += w
            ticks.append((y, lab))
        ax.text(102, 2.55 * i + 0.5, alpha_label(a), va="center", fontsize=8)
    ax.set_yticks(*zip(*ticks))
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0 %", "50 %", "100 %"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    key = [plt.Rectangle((0, 0), 1, 1, alpha=0)] + [plt.Rectangle((0, 0), 1, 1, color=c) for c in BANK_COLORS]
    fig.legend(key, ["Ngân hàng", *map(str, range(5))], loc="outside upper center", ncols=6, handlelength=1.2, columnspacing=1.2)
    return fig


def partition_label_dist(variant):
    """Hàng trên: số giao dịch của từng ngân hàng; hàng dưới: tỉ lệ gian lận (thang log, vì trải từ 0,01 % đến 15 %)."""
    d = partition_stats(variant)
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 2.9), sharex=True, sharey="row")
    pool = 100 * d.loc[1.0].n_fraud.sum() / d.loc[1.0].n.sum()
    for (ax, bx), a, letter in zip(axes.T, ALPHAS, "abc"):
        g = d.loc[a]
        ax.bar(g.index - 0.2, g.n_normal, 0.38, color=BANK_COLORS[3], label="hợp lệ")
        ax.bar(g.index + 0.2, g.n_fraud.clip(lower=0.7), 0.38, color=INK, label="gian lận")
        for b, n in g.n_fraud.items():                           # số ba chữ số rộng hơn cột: canh trái để không đè cột bên cạnh
            ax.text(*((b + 0.03, n * 1.25) if n >= 100 else (b + 0.2, max(n, 0.7) * 1.25)), n, ha="left" if n >= 100 else "center", fontsize=7)
        ax.set_yscale("log")
        ax.set_ylim(0.7, 6e5)
        ax.grid(axis="y")
        panel(ax, letter, alpha_label(a))
        bx.axhline(pool, color=MUTED, lw=1, ls=(0, (6, 4)), label=f"gộp 5 ngân hàng: {vn(pool, 2)} %")
        for b, r in g.fraud_rate_pct.items():                    # ngân hàng không có ca gian lận: vòng rỗng ở đáy
            y = max(r, 0.005)
            bx.plot(b, y, marker="o", ls="none", color=INK, **({} if r else {"mfc": "white", "mec": INK, "mew": 1}))
            bx.annotate(vn(r, 2 if r < 1 else 1) if r else "0", (b, y), textcoords="offset points", ha="center", fontsize=7,
                        xytext=(0, -10 if 0.02 < r < pool else 4.5))
        bx.set_yscale("log")
        bx.set_ylim(0.003, 90)
        bx.set_yticks([0.01, 0.1, 1, 10], ["0,01", "0,1", "1", "10"])
        bx.minorticks_off()
        bx.grid(axis="y")
        bx.set_xticks(range(5))
        bx.set_xlabel("Ngân hàng")
    axes[0, 0].set_ylabel("Số giao dịch")
    axes[1, 0].set_ylabel("Tỉ lệ gian lận (%)")
    axes[0, 0].legend(loc="upper left", ncols=2)
    axes[1, 0].legend(loc="upper left")
    return fig


for _v in ("min20", "pure"):
    FIGURES[f"partition_class_share_{_v}"] = partial(partition_class_share, _v)
    FIGURES[f"partition_label_dist_{_v}"] = partial(partition_label_dist, _v)


# ---------------------------------------------------------------- E1
@figure
def e1_auprc():
    """AUPRC của mô hình tập trung, FedAvg và tự train, theo alpha (mean ± std qua 5 seed)."""
    s = pd.read_csv(RES / "e1_summary.csv", encoding="utf-8-sig")
    s = s[s.variant == "min20"]
    m = s.auprc.str.split(" ± ", expand=True).astype(float)
    s = s.assign(mean=m[0], std=m[1]).set_index(["setting", "model", "alpha"])
    blocks = [("Tập trung", "central", ["xgboost", "mlp", "logreg"]), ("Liên kết", "fedavg", ["mlp"]),
              ("Tự train", "local", ["xgboost", "mlp", "logreg"])]
    name = {"xgboost": "XGBoost", "mlp": "MLP", "logreg": "LR"}
    fig, ax = plt.subplots(figsize=(COL1, 2.9))
    y, ticks, labels = 0.0, [], []
    for bi, (block, setting, models) in enumerate(blocks):
        if bi:
            ax.axhline(y - 0.5, color=GRID, lw=0.8)
        for model in models:
            for i, a in enumerate(ALPHAS):
                r = s.loc[(setting, model, a)]
                ax.errorbar(r["mean"], y + dodge(i, 3, 0.24), xerr=r["std"], ls="none", elinewidth=1,
                            label=alpha_label(a) if not ticks else None, **ALPHA[a])
            ticks.append(y)
            labels.append("FedAvg (MLP)" if setting == "fedavg" else f"{name[model]} {block.lower()}")
            y += 1
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlabel("AUPRC trên test toàn cục")
    clean(ax, grid="x", comma="x")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    return fig


# ---------------------------------------------------------------- E2
@figure
def e2_convergence():
    """AUPRC của FedAvg theo vòng (mean ± std qua 5 seed)."""
    d = pd.read_csv(RES / "e2_convergence_table.csv")
    d = d[d.variant == "min20"]
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    for a in ALPHAS:
        g, st = d[d.alpha == a], ALPHA[a]
        ax.fill_between(g["round"], g["mean"] - g["std"], g["mean"] + g["std"], color=st["color"], alpha=0.15, lw=0)
        ax.plot(g["round"], g["mean"], label=alpha_label(a), markevery=(5 + 5 * ALPHAS.index(a), 20), lw=1.2, **st)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Vòng")
    ax.set_ylabel("AUPRC trên test toàn cục")
    clean(ax)
    ax.legend(loc="lower right")
    return fig


@figure
def e2_bank_gain():
    """Lợi ích của FedAvg cho từng ngân hàng theo số ca gian lận ngân hàng đó có."""
    d = pd.read_csv(RES / "e2_bank_gain.csv")
    d = d[d.variant == "min20"]
    fig, ax = plt.subplots(figsize=(COL1, 2.1))
    ax.axhline(0, color=MUTED, lw=0.8)
    for a in ALPHAS:
        g = d[d.alpha == a]
        ax.plot(g.n_fraud_train, g.gain_global, ls="none", label=alpha_label(a), **ALPHA[a])
    ax.set_xscale("log")
    ax.set_xticks([15, 30, 60, 120, 240])
    ax.minorticks_off()
    ax.set_xlabel("Số ca gian lận trong train (thang log)")
    ax.set_ylabel("AUPRC: FedAvg − tự train")
    clean(ax)
    ax.legend(loc="upper right")
    return fig


# ---------------------------------------------------------------- E3
MODES = ["0.5", "1", "2", "4", "8", "clip_only", "off_same_cfg"]
MODE_X = {"0.5": -1, "1": 0, "2": 1, "4": 2, "8": 3, "clip_only": 4.3, "off_same_cfg": 5.3}
MODE_TICK = {"clip_only": "chỉ\ncắt", "off_same_cfg": "không\nDP"}


def eps_axis(ax):
    ax.axvline(3.65, color=MUTED, lw=0.6, ls=":")
    ax.set_xticks(list(MODE_X.values()), [MODE_TICK.get(m, vn(float(m)) if m not in MODE_TICK else "") for m in MODE_X])
    ax.set_xlim(-1.4, 5.7)
    ax.set_xlabel("ε của mỗi ngân hàng (δ = 10⁻⁶)")


@figure
def e3_eps_auprc():
    """AUPRC theo epsilon, 300 vòng: chấm nhỏ là từng seed, đường là trung bình 5 seed; nét chấm là MLP tự train.

    Vẽ từng seed thay cho mean ± std vì có lần chạy sụp (AUPRC gần 0), khi đó mean - std xuống dưới 0."""
    d = pd.read_csv(RES / "e3_v2_bank_gain.csv")
    d = d.assign(mode=d["mode"].astype(str)).drop_duplicates(["alpha", "seed", "mode"])
    loc = pd.read_csv(RES / "e3_v2_vs_local.csv").groupby("alpha").local_mean.first()
    fig, ax = plt.subplots(figsize=(COL1, 2.6))
    for i, a in enumerate(DP_ALPHAS):
        g = d[d.alpha == a].pivot(index="mode", columns="seed", values="fl_auprc_global").loc[MODES]
        x = np.array([MODE_X[m] for m in MODES]) + dodge(i, 2, 0.22)
        st = ALPHA[a]
        ax.plot(x, g, ls="none", color=st["color"], marker=st["marker"], ms=2.6, mew=0, alpha=0.45)
        m = g.mean(axis=1).to_numpy()
        ax.plot(x[:5], m[:5], label=f"FedAvg + DP, {alpha_label(a)}", **st)
        ax.plot(x[5:], m[5:], ls="none", **st)
        ax.axhline(loc[a], color=st["color"], lw=1.1, ls=(0, (1, 1.5)), label=f"MLP tự train, {alpha_label(a)}")
    eps_axis(ax)
    ax.set_ylabel("AUPRC trên test toàn cục")
    ax.set_ylim(-0.03, 0.86)
    clean(ax, comma="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    return fig


@figure
def e3_sigma():
    """Hệ số nhiễu của DP-SGD theo số mẫu train của ngân hàng; mỗi dãy điểm là một epsilon."""
    d = pd.read_csv(RES / "e3_v2_per_bank.csv")
    d = d[d.dp_mode == "dp"]
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    for i, (e, g) in enumerate(d.groupby("target_epsilon", sort=True)):
        c = EPS_RAMP(0.95 - 0.1 * i)
        ax.plot(g.n_train, g.noise_multiplier, ls="none", marker="o", ms=2.8, mew=0, color=c)
        last = g.loc[g.n_train.idxmax()]
        ax.annotate(f"ε = {vn(e)}", (last.n_train, last.noise_multiplier), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(900, 4.6e5)
    ax.set_xticks([1e3, 1e4, 1e5], ["1 000", "10 000", "100 000"])
    ax.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    ax.minorticks_off()
    ax.grid(axis="y")
    ax.set_xlabel("Số mẫu train của ngân hàng (thang log)")
    ax.set_ylabel("Hệ số nhiễu σ (thang log)")
    return fig


# ---------------------------------------------------------------- E4
@figure
def e4_mia():
    """AUC của tấn công membership inference trên mẫu gian lận theo epsilon (CI 95 % t qua 5 seed)."""
    d = pd.read_csv(RES / "e4_mia_summary.csv")
    d = d[(d.scope == "pooled") & (d.attack == "loss") & (d.group == "fraud")]
    d = d.assign(mode=d["mode"].astype(str).replace("off300", "off_same_cfg"))
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    ax.axhline(0.5, color=MUTED, lw=1.1, ls=(0, (6, 4)), label="0,5 = đoán mò")
    for i, a in enumerate(DP_ALPHAS):
        g = d[d.alpha == a].set_index("mode").loc[MODES]
        x = np.array([MODE_X[m] for m in MODES]) + dodge(i, 2, 0.16)
        err = [g.auc_mean - g.auc_ci_low, g.auc_ci_high - g.auc_mean]
        ax.errorbar(x, g.auc_mean, yerr=err, ls="none", elinewidth=1, label=alpha_label(a), **ALPHA[a])
    eps_axis(ax)
    ax.set_ylabel("AUC tấn công (mẫu gian lận)")
    clean(ax, comma="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    return fig


@figure
def e4_tradeoff():
    """AUPRC của mô hình so với AUC tấn công trên mẫu gian lận; thanh ngang là CI 95 % qua 5 seed."""
    d = pd.read_csv(RES / "e4_mia_summary.csv")
    d = d[(d.scope == "pooled") & (d.attack == "loss") & (d.group == "fraud")]
    t = pd.read_csv(RES / "e4_tradeoff.csv").query("group == 'fraud' and attack == 'loss'")
    d = d.merge(t[["alpha", "mode", "auprc_mean"]], on=["alpha", "mode"])
    d = d.assign(mode=d["mode"].astype(str).replace("off300", "off_same_cfg"))
    fig, ax = plt.subplots(figsize=(COL1, 2.7))
    ax.axvline(0.5, color=MUTED, lw=1.1, ls=(0, (6, 4)))
    for a in DP_ALPHAS:
        g, st = d[d.alpha == a].set_index("mode").loc[MODES], ALPHA[a]
        ax.errorbar(g.auc_mean, g.auprc_mean, xerr=[g.auc_mean - g.auc_ci_low, g.auc_ci_high - g.auc_mean], ls="none",
                    ecolor=st["color"], elinewidth=0.7, capsize=0, alpha=0.45)
        ax.plot(g.auc_mean, g.auprc_mean, lw=0.9, label=alpha_label(a), **st)
        if a == 1.0:
            ax.annotate("không DP", (g.auc_mean["off_same_cfg"], g.auprc_mean["off_same_cfg"]), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=7)
        else:
            ax.annotate("ε = 0,5", (g.auc_mean["0.5"], g.auprc_mean["0.5"]), xytext=(12, 5), textcoords="offset points", fontsize=7)
    ax.set_ylim(-0.08, 0.86)
    ax.set_xlabel("AUC tấn công, mẫu gian lận (0,5 = đoán mò)")
    ax.set_ylabel("AUPRC trên test toàn cục")
    clean(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    return fig


@figure
def e4_roc_fraud():
    """ROC của tấn công trên mẫu gian lận (mỗi đường một seed) so với cận của (epsilon, delta)-DP."""
    q = pd.read_csv(RES / "e4_mia.csv", dtype={"mode": str}).query("scope == 'pooled' and group == 'fraud' and attack == 'loss'")
    low = 1 / q.set_index("run_id").n_nonmember                  # dưới mức này là dưới độ phân giải của mẫu
    r = pd.read_csv(RES / "e4_mia_roc.csv", dtype={"mode": str}).query("group == 'fraud' and attack == 'loss'")
    r = r[(r.fpr >= r.run_id.map(low)) & (r.tpr > 0)]
    cols, f = ["off300", "8", "4", "2", "1", "0.5"], np.logspace(-2.2, 0, 60)
    fig, axes = plt.subplots(2, len(cols), figsize=(COL2, 2.75), sharex=True, sharey=True)
    for row, a in zip(axes, DP_ALPHAS):
        for ax, m in zip(row, cols):
            for _, c in r[(r.alpha == a) & (r["mode"] == m)].groupby("seed"):
                ax.plot(c.fpr, c.tpr, color=ALPHA[a]["color"], lw=0.8, alpha=0.8)
            ax.plot(f, f, color=MUTED, lw=1, ls=(0, (6, 4)))
            if m != "off300":
                ax.plot(f, np.minimum(np.exp(float(m)) * f + 1e-6, 1), color=INK, lw=1.1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.006, 1.15)
            ax.set_ylim(0.006, 1.3)
            ax.set_xticks([0.01, 0.1, 1], ["0,01", "0,1", "1"])
            ax.set_yticks([0.01, 0.1, 1], ["0,01", "0,1", "1"])
            ax.minorticks_off()
            ax.grid(axis="both")
            if a == DP_ALPHAS[0]:
                ax.set_title("không DP" if m == "off300" else f"ε = {vn(float(m))}")
            else:
                ax.set_xlabel("FPR")
        row[0].set_ylabel(f"{alpha_label(a)}\nTPR")
    key = [plt.Line2D([], [], color=INK, lw=1.1), plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (6, 4)))]
    fig.legend(key, ["cận DP: TPR = exp(ε)·FPR + δ", "đoán mò"], loc="outside upper center", ncols=2)
    return fig


# ---------------------------------------------------------------- E5
@figure
def e5_shapley():
    """Tỉ trọng Shapley so với tỉ trọng dữ liệu của từng ngân hàng; hai đường là hai quy tắc chia kia."""
    r = pd.read_csv(RES / "e5_rules.csv")
    r = r[r.variant == "min20"]
    tot = r.v_all - r.v_empty
    r = r.assign(share=r.shapley / tot, data=r.by_size / tot)
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    xs = np.geomspace(r.data.min(), 1, 80)
    ax.plot(xs, xs, color=MUTED, lw=1.1, ls=(0, (6, 4)), label="chia theo số mẫu")
    ax.axhline(0.2, color=MUTED, lw=1.1, label="chia đều (1/5)")
    for a in ALPHAS:
        g = r[r.alpha == a]
        ax.plot(g.data, g.share, ls="none", label=alpha_label(a), **ALPHA[a])
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1])
    ax.minorticks_off()
    ax.set_xlabel("Tỉ trọng dữ liệu train của ngân hàng (thang log)")
    ax.set_ylabel("Tỉ trọng Shapley")
    clean(ax)
    ax.legend(loc="upper left")
    return fig


@figure
def e5_value_by_size():
    """Giá trị liên minh theo số ngân hàng (mean ± std qua mọi liên minh cùng kích thước và 5 seed)."""
    d = pd.read_csv(RES / "e5_value_by_size.csv")
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    for i, a in enumerate(ALPHAS):
        g = d[d.alpha == a]
        ax.errorbar(g["size"] + dodge(i, 3, 0.1), g["mean"], yerr=g["std"], elinewidth=1, label=alpha_label(a), **ALPHA[a])
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Số ngân hàng trong liên minh |S|")
    ax.set_ylabel("Giá trị v(S) (AUPRC)")
    clean(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    return fig


# ---------------------------------------------------------------- E6
@figure
def e6_participation():
    """Số cặp (ngân hàng, seed) có U > 0 ở từng epsilon, chi phí tuyến tính, mỗi đường một mức k."""
    d = pd.read_csv(RES / "e6_participation.csv")
    d = d[d.cost_form == "linear"]
    ks, eps = sorted(d.k.unique()), sorted(d.eps.unique())
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.45), sharey=True)
    for ax, a, letter in zip(axes, DP_ALPHAS, "ab"):
        for i, k in enumerate(ks):
            g = d[(d.alpha == a) & (d.k == k)].set_index("eps").loc[eps]
            c = K_RAMP(0.98 - 0.56 * i / (len(ks) - 1))
            ax.plot(range(len(eps)), g.n_join, color=c, marker="osD^vp"[i], ms=3.6, lw=1.2, label=f"k = {vn(k)}")
        ax.set_xticks(range(len(eps)), ["∞" if np.isinf(e) else vn(e) for e in eps])
        ax.set_ylim(-0.7, 25)
        ax.set_yticks(range(0, 26, 5))
        ax.set_xlabel("ε chung (∞: không DP)")
        clean(ax, comma="y")
        panel(ax, letter, alpha_label(a))
    axes[0].set_ylabel("Số cặp muốn tham gia")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    return fig


@figure
def e6_free_rider():
    """Tỉ lệ còn tham gia theo k của từng nhóm; đường: chi phí tuyến tính, dải: khoảng giữa 3 dạng chi phí."""
    d = pd.read_csv(RES / "e6_free_rider.csv")
    d = d.assign(share=d.n_join_best / d.n_pairs)
    ks = sorted(d.k.unique())
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.5), sharey=True)
    for ax, a, letter in zip(axes, DP_ALPHAS, "ab"):
        for g, st in GROUP.items():
            x = d[(d.alpha == a) & (d.group == g)]
            t = x.pivot(index="k", columns="cost_form", values="share").loc[ks]
            ax.fill_between(range(len(ks)), t.min(axis=1), t.max(axis=1), color=st["color"], alpha=0.15, lw=0)
            ax.plot(range(len(ks)), t.linear, label=f"{GROUP_LABEL[g]} (n = {x.n_pairs.iloc[0]})", **st)
        ax.set_xticks(range(len(ks)), [vn(k) for k in ks])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
        ax.set_ylim(-0.03, 1.04)
        ax.set_xlabel("Chi phí riêng tư tối đa k (AUPRC)")
        ax.grid(axis="y")
        ax.legend(loc="upper right")
        panel(ax, letter, alpha_label(a))
    axes[0].set_ylabel("Tỉ lệ cặp còn tham gia")
    return fig


@figure
def e6_loop():
    """Vòng lặp tham gia khi không DP: số ngân hàng còn lại nếu chỉ hỏi một lần, so với sau khi liên minh đã ổn định."""
    d = pd.read_csv(RES / "e6_loop_summary.csv")
    d = d[(d.part == "nodp") & (d.baseline == "ep100") & (d.order == "simultaneous") & (d.theta == 0)]
    ks = sorted(d.k.unique())
    x = range(len(ks))
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.3), sharey=True)
    for ax, a, letter in zip(axes, ALPHAS, "abc"):
        g = d[d.alpha == a].set_index("k").loc[ks]
        ax.fill_between(x, g.n_final, g.n_static, color=ALPHA[a]["color"], alpha=0.13, lw=0)
        ax.plot(x, g.n_static, color=MUTED, ls=(0, (4, 2)), marker="o", mfc="white", mec=MUTED, mew=1, label="hỏi một lần")
        ax.plot(x, g.n_final, label="sau vòng lặp", **ALPHA[a])
        ax.set_xticks(x, [vn(k) for k in ks])
        ax.set_yticks(range(0, 26, 5))
        ax.set_ylim(-0.8, 26)
        ax.set_xlabel("Chi phí riêng tư k (AUPRC)")
        clean(ax, comma="y")
        ax.legend(loc="upper right")
        panel(ax, letter, alpha_label(a))
    axes[0].set_ylabel("Số ngân hàng còn lại (trên 25)")
    return fig


# ---------------------------------------------------------------- dataset thứ hai
E3_PREFIX = {"ULB": "e3_v2", "Sparkov": "e3_sparkov"}


@figure
def sparkov_eps_auprc():
    """AUPRC theo epsilon trên hai dataset: chấm nhỏ là từng seed, đường là trung bình; nét chấm ngang là MLP tự train."""
    loc = pd.read_csv(RES / "dataset2_eps_auprc.csv").groupby(["dataset", "alpha"]).local_mlp_mean.first()
    modes = MODES[1:]                                            # Sparkov không chạy epsilon = 0,5
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.5), sharey=True)
    for ax, a, letter in zip(axes, DP_ALPHAS, "ab"):
        for i, (ds, prefix) in enumerate(E3_PREFIX.items()):
            d, st = pd.read_csv(RES / f"{prefix}_collapse.csv", dtype={"mode": str}), DATASET[ds]
            g = d[d.alpha == a].pivot(index="mode", columns="seed", values="auprc").loc[modes]
            x = np.array([MODE_X[m] for m in modes]) + dodge(i, 2, 0.2)
            ax.plot(x, g, ls="none", color=st["color"], marker=st["marker"], ms=2, mew=0, alpha=0.45)
            st = {**st, "ms": 3.6}
            m = g.mean(axis=1).to_numpy()
            ax.plot(x[:4], m[:4], label=f"{ds}: FedAvg + DP", **st)
            ax.plot(x[4:], m[4:], ls="none", **st)
            ax.axhline(loc[ds, a], color=st["color"], lw=1.1, ls=(0, (1, 1.5)), label=f"{ds}: MLP tự train")
        eps_axis(ax)
        ax.set_xticks([MODE_X[m] for m in modes], [{"clip_only": "cắt", "off_same_cfg": "∞"}.get(m) or vn(float(m)) for m in modes])
        ax.set_xlim(-0.4, 5.7)
        ax.set_xlabel("ε (∞: không DP)")
        ax.set_ylim(-0.03, 0.86)
        clean(ax, comma="y")
        panel(ax, letter, alpha_label(a))
    axes[0].set_ylabel("AUPRC trên test toàn cục")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    return fig


@figure
def sparkov_clip():
    """FedAvg không DP so với chỉ cắt gradient, theo vòng, alpha = 1: đường mảnh là từng seed, đường đậm là trung bình."""
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2), sharey=True)
    style = {"off_same_cfg": ("không DP", INK, "-"), "clip_only": ("chỉ cắt gradient (C = 3)", DATASET["ULB"]["color"], (0, (4, 1.5)))}
    for ax, (ds, prefix), letter in zip(axes, E3_PREFIX.items(), "ab"):
        runs = pd.read_csv(RES / f"{prefix}_collapse.csv", dtype={"mode": str}).query("alpha == 1")[["run_id", "mode"]]
        h = pd.read_csv(RES / f"{prefix}_history.csv").merge(runs, on="run_id")
        for m, (lab, c, ls) in style.items():
            w = h[h["mode"] == m].pivot(index="round", columns="seed", values="test_auprc")
            ax.plot(w.index, w, color=c, lw=0.5, alpha=0.3)
            ax.plot(w.index, w.mean(axis=1), color=c, ls=ls, label=lab)
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 0.9)
        ax.set_xlabel("Vòng")
        clean(ax)
        panel(ax, letter, ds)
    axes[0].set_ylabel("AUPRC trên test toàn cục")
    axes[0].legend(loc="lower right")
    return fig


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    names = sys.argv[1:] or list(FIGURES)
    if bad := set(names) - set(FIGURES):
        raise SystemExit(f"Không có hình {sorted(bad)}; chọn trong {list(FIGURES)}")
    apply_style()
    for n in names:
        paths = save_fig(FIGURES[n](), n)
        print("ghi", ", ".join(str(p.relative_to(ROOT)) for p in paths))


if __name__ == "__main__":
    main()
