"""Vẽ lại 4 hình phân chia ULB (partition_label_dist_*, partition_class_share_*) theo đúng cách chia
của các thí nghiệm, thay cho bản cũ ngày 11/12/2026 trong notebooks/02_dirichlet_partition.ipynb
(bản cũ dùng seed 42, chưa tách test toàn cục cố định, nhãn "Bank 1–5").

Cách chia lấy từ configs/e1.yaml qua data.load_splits, tức đúng dữ liệu mà run_federated dùng:
  - test toàn cục cố định (split_seed 2026, data/global_test_idx.npy) tách ra TRƯỚC, không chia cho ngân hàng;
  - phần còn lại chia Dirichlet cho 5 ngân hàng, bank_id 0–4; min20 (bản chính) và pure (phụ lục);
  - mỗi ngân hàng tự tách train / val / test 70 / 15 / 15.
Số trên hình là tổng train + val + test của từng ngân hàng (không gồm test toàn cục).

Kiểm tra: với mọi (variant, alpha, seed 0–4), n_train, n_fraud_train, n_fraud_test của từng ngân hàng phải
trùng với số FedAvg E1 đã ghi (results/e1_per_bank.csv); lệch thì dừng.

Ghi:
  results/partition_bank_stats.csv     thống kê từng ngân hàng, mọi seed 0–4 (hình chỉ vẽ một seed)
  figures/partition_label_dist_{min20,pure}.{pdf,png}
  figures/partition_class_share_{min20,pure}.{pdf,png}

    python scripts/plot_partitions.py [--seed 0]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import load_config, validate_run  # noqa: E402
from data import LABEL, load_splits  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
VARIANTS = ("min20", "pure")
ALPHAS = (100.0, 1.0, 0.1)
SEEDS = (0, 1, 2, 3, 4)
SPLITS = ("train", "val", "test")

# Giữ nguyên bảng màu và kiểu của notebook 02 (đã kiểm tra mù màu)
C_NORMAL, C_FRAUD = "#257de0", "#f47230"
BANK_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "font.size": 10,
})
TITLE = {"pure": "pure Dirichlet", "min20": r"Dirichlet with $\geq$20 frauds per bank"}


def alpha_label(a: float) -> str:
    return f"{a:g}"


def bank_stats(run: dict) -> tuple[pd.DataFrame, dict]:
    """Thống kê từng ngân hàng cho mọi (variant, alpha, seed); kèm thông tin test toàn cục."""
    rows, test_info = [], None
    for v in VARIANTS:
        for a in ALPHAS:
            for s in SEEDS:
                cfg = validate_run(run | {"alpha": a, "variant": v, "seed": s})
                splits, gtest = load_splits(cfg)
                if test_info is None:
                    test_info = {"n": len(gtest), "n_fraud": int(gtest[LABEL].sum())}
                for b, sets in sorted(splits.items()):
                    r = {"variant": v, "alpha": a, "seed": s, "bank_id": b}
                    for k in SPLITS:
                        r[f"n_{k}"] = len(sets[k])
                        r[f"n_fraud_{k}"] = int(sets[k][LABEL].sum())
                    rows.append(r)
    t = pd.DataFrame(rows)
    t["n"] = t[[f"n_{k}" for k in SPLITS]].sum(axis=1)
    t["n_fraud"] = t[[f"n_fraud_{k}" for k in SPLITS]].sum(axis=1)
    t["n_normal"] = t.n - t.n_fraud
    t["fraud_rate_pct"] = 100 * t.n_fraud / t.n
    grp = t.groupby(["variant", "alpha", "seed"])
    t["share_of_fraud_pct"] = 100 * t.n_fraud / grp.n_fraud.transform("sum")
    t["share_of_normal_pct"] = 100 * t.n_normal / grp.n_normal.transform("sum")
    return t, test_info


def check_against_e1(t: pd.DataFrame) -> int:
    """So với số FedAvg E1 đã ghi; trả về số dòng (ngân hàng × lần chạy) đã đối chiếu."""
    runs = pd.read_csv(RES / "e1_runs.csv")
    runs = runs[runs.setting == "fedavg"][["run_id", "alpha", "variant", "seed"]]
    per_bank = pd.read_csv(RES / "e1_per_bank.csv").merge(runs, on="run_id")
    m = t.merge(per_bank, on=["variant", "alpha", "seed", "bank_id"], suffixes=("", "_e1"),
                validate="one_to_one")
    if len(m) != len(t):
        raise SystemExit(f"Chỉ đối chiếu được {len(m)}/{len(t)} dòng với e1_per_bank.csv")
    for col, ref in (("n_train", "n_train_e1"), ("n_fraud_train", "n_fraud_train_e1"),
                     ("n_fraud_test", "n_fraud_test_e1")):
        bad = m[m[col] != m[ref]]
        if len(bad):
            raise SystemExit(f"{col} lệch với E1:\n{bad[['variant', 'alpha', 'seed', 'bank_id', col, ref]]}")
    return len(m)


def plot_label_dist(t: pd.DataFrame, v: str, seed: int, pool_rate: float) -> plt.Figure:
    banks = np.arange(5)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    w = 0.38
    for j, a in enumerate(ALPHAS):
        d = t[(t.variant == v) & (t.alpha == a) & (t.seed == seed)].set_index("bank_id").loc[banks]
        ax = axes[0, j]
        ax.bar(banks - w / 2 - 0.01, d.n_normal, w, color=C_NORMAL, label="Normal")
        ax.bar(banks + w / 2 + 0.01, d.n_fraud.clip(lower=0.8), w, color=C_FRAUD, label="Fraud")
        ax.set_yscale("log")
        ax.set_ylim(0.7, 5e5)
        for b, n in zip(banks, d.n_fraud):
            ax.text(b + w / 2, max(n, 0.8) * 1.3, f"{n}", ha="center", fontsize=8)
        ax.set_title(rf"$\alpha = {alpha_label(a)}$")
        ax2 = axes[1, j]
        ax2.bar(banks, d.fraud_rate_pct, 0.6, color=C_FRAUD)
        ax2.axhline(pool_rate, ls="--", lw=1, color="#666666",
                    label=f"All banks pooled ({pool_rate:.2f}%)")
        ax2.set_xticks(banks, [f"Bank {b}" for b in banks])
        ax2.set_ylim(0, max(d.fraud_rate_pct.max(), pool_rate) * 1.25)
        for b, r in zip(banks, d.fraud_rate_pct):
            ax2.text(b, r, f"{r:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0, 0].set_ylabel("Transactions (log)")
    axes[1, 0].set_ylabel("Fraud rate (%)")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.suptitle(f"ULB label distribution across 5 banks ({TITLE[v]}; seed {seed}; "
                 "global test set excluded)", y=1.0)
    fig.tight_layout()
    return fig


def plot_class_share(t: pd.DataFrame, v: str, seed: int) -> plt.Figure:
    banks = np.arange(5)
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.6), sharey=True)
    for ax, a in zip(axes, ALPHAS):
        d = t[(t.variant == v) & (t.alpha == a) & (t.seed == seed)].set_index("bank_id").loc[banks]
        for row, col in enumerate(["share_of_normal_pct", "share_of_fraud_pct"]):
            left = 0.0
            for b in banks:
                share = d.loc[b, col] / 100
                ax.barh(row, share, left=left, color=BANK_COLORS[b], height=0.6, edgecolor="white",
                        linewidth=1.5, label=f"Bank {b}" if row == 0 else None)
                if share > 0.07:
                    ax.text(left + share / 2, row, f"{100 * share:.0f}%", ha="center", va="center",
                            fontsize=8, color="#191919")
                left += share
        ax.set_yticks([0, 1], ["Normal", "Fraud"])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
        ax.set_title(rf"$\alpha = {alpha_label(a)}$")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.suptitle(f"Share of each class held by each bank ({TITLE[v]}; seed {seed}; "
                 "global test set excluded)", y=1.03)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0, choices=SEEDS, help="seed vẽ trên hình")
    args = ap.parse_args()

    run = load_config(ROOT / "configs" / "e1.yaml")["run"]
    t, test_info = bank_stats(run)
    n_checked = check_against_e1(t)
    t.to_csv(RES / "partition_bank_stats.csv", index=False)

    one = t[(t.variant == "min20") & (t.alpha == 100.0) & (t.seed == args.seed)]
    pool_n, pool_fraud = int(one.n.sum()), int(one.n_fraud.sum())
    pool_rate = 100 * pool_fraud / pool_n
    print(f"Test toàn cục: {test_info['n']} dòng, {test_info['n_fraud']} gian lận (không chia cho ngân hàng)")
    print(f"Chia cho ngân hàng: {pool_n} dòng, {pool_fraud} gian lận ({pool_rate:.3f} %)")
    print(f"Đối chiếu với results/e1_per_bank.csv: {n_checked} dòng khớp (n_train, n_fraud_train, n_fraud_test)")

    FIG.mkdir(exist_ok=True)
    for v in VARIANTS:
        for name, fig in ((f"partition_label_dist_{v}", plot_label_dist(t, v, args.seed, pool_rate)),
                          (f"partition_class_share_{v}", plot_class_share(t, v, args.seed))):
            for ext in ("pdf", "png"):
                fig.savefig(FIG / f"{name}.{ext}")
            plt.close(fig)
            print("Đã ghi", f"figures/{name}.pdf", "và .png")

    cols = ["n", "n_fraud", "fraud_rate_pct", "share_of_fraud_pct"]
    shown = t[t.seed == args.seed].set_index(["variant", "alpha", "bank_id"])[cols]
    print(f"\nSố trên hình (seed {args.seed}):")
    print(shown.round(2).to_string())


if __name__ == "__main__":
    main()
