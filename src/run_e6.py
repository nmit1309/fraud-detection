"""E6: ngân hàng có muốn tham gia FL không, tuỳ ε và chi phí riêng tư (không train).

    python src/run_e6.py --smoke
    python src/run_e6.py

Với mỗi (alpha, seed, ngân hàng) và mỗi lựa chọn ε (hoặc ε = ∞, tức không DP):
    U = gain_global(ε) - c(ε; k)
gain_global lấy từ E3 v2: AUPRC test toàn cục của FedAvg (có DP) trừ AUPRC của MLP local.
c là một trong 3 dạng chi phí riêng tư trong privacy_cost.py, k là chi phí tối đa.
Ngân hàng tham gia nếu có lựa chọn với U > 0; không tham gia thì U = 0.

Giả định (ghi vào LIMITATIONS.md):
- gain_global(ε) đo khi CẢ 5 ngân hàng cùng dùng ε, nên đây là quyết định "vào liên minh 5
  ngân hàng hay không", không mô phỏng việc rời đi làm liên minh thay đổi (cần train lại).
- c(ε) và k là giả định mô hình, không đo được từ dữ liệu: kết luận phải đúng với nhiều k, nhiều dạng c.
- Lợi ích ở ε nhỏ là trong ngân sách 300 vòng, chưa hội tụ (xem LIMITATIONS.md).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import privacy_cost as pc
from config import load_config

ROOT = Path(__file__).resolve().parents[1]
COST = {"linear": pc.cost_linear, "log": pc.cost_log, "saturating": pc.cost_saturating}
KEY = ["alpha", "seed", "bank_id"]


def options(cfg):
    """Mỗi dòng: (alpha, seed, bank_id, eps, gain). eps = inf là không DP."""
    g = pd.read_csv(ROOT / cfg["source"])
    g["mode"] = g["mode"].astype(str)
    g = g[g.alpha.isin([float(a) for a in cfg["alphas"]])]
    names = {f"{e:g}": float(e) for e in cfg["eps"]} | {cfg["no_dp_mode"]: np.inf}
    g = g[g["mode"].isin(names)].copy()
    g["eps"] = g["mode"].map(names)
    g["bank_id"] = g["bank_id"].astype(int)
    return g[KEY + ["eps", "gain_global"]]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "e6.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="không dùng, giữ cho đúng quy ước")
    a = ap.parse_args()
    cfg = load_config(a.config, a.smoke)
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    fig_dir = ROOT / "figures" / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if cfg["eps_cap"] <= max(cfg["eps"]):
        raise ValueError("eps_cap phải lớn hơn ε lớn nhất trong lưới (xem e6.yaml)")
    pc.EPS_MAX = float(cfg["eps_cap"])   # các hàm chi phí đọc biến này mỗi lần gọi

    opt = options(cfg)
    eps_all = sorted(opt.eps.unique())
    n_expected = len(cfg["alphas"]) * 5 * 5 * len(eps_all)
    if len(opt) != n_expected:
        raise RuntimeError(f"Dữ liệu lợi ích có {len(opt)} dòng, cần {n_expected}: thiếu ε hoặc seed.")

    # lợi ích trung bình theo ngân hàng, chưa trừ chi phí
    bank = (opt.groupby(["alpha", "bank_id", "eps"]).gain_global
            .agg(mean_gain="mean", n_pos=lambda x: int((x > 0).sum()), n_seeds="count").reset_index())
    bank.to_csv(out / "e6_bank_gain_mean.csv", index=False)

    part, best = [], []
    for form, fn in COST.items():
        if form not in cfg["cost_forms"]:
            continue
        for k in cfg["k_grid"]:
            d = opt.assign(cost=fn(opt.eps.to_numpy(), k))
            d["U"] = d.gain_global - d.cost
            for al, da in d.groupby("alpha"):
                pairs = da[KEY[1:]].drop_duplicates().shape[0]
                for e, de in da.groupby("eps"):
                    part.append({"alpha": al, "cost_form": form, "k": k, "eps": e, "n_pairs": pairs,
                                 "n_join": int((de.U > 0).sum()), "mean_U": de.U.mean()})
                top = da.loc[da.groupby(KEY[1:]).U.idxmax()]
                join = top[top.U > 0]
                row = {"alpha": al, "cost_form": form, "k": k, "n_pairs": pairs, "n_join": len(join),
                       "n_none": pairs - len(join)}
                row |= {f"n_eps_{e:g}": int((join.eps == e).sum()) for e in eps_all}
                best.append(row)
    part, best = pd.DataFrame(part), pd.DataFrame(best)
    part["eps_cap"] = best["eps_cap"] = pc.EPS_MAX
    part.to_csv(out / "e6_participation.csv", index=False)
    best.to_csv(out / "e6_best_choice.csv", index=False)

    for al, b in best.groupby("alpha"):
        print(f"\nalpha = {al:g}: số cặp (ngân hàng, seed) tham gia khi chọn ε tốt nhất (tối đa {b.n_pairs.iloc[0]})")
        print(b.pivot(index="k", columns="cost_form", values="n_join").to_string())

    # hình: tỉ lệ tham gia theo ε cố định, mỗi đường một k
    forms = [f for f in COST if f in cfg["cost_forms"]]
    alphas = sorted(part.alpha.unique(), reverse=True)
    fig, ax = plt.subplots(len(alphas), len(forms), figsize=(4 * len(forms), 3.3 * len(alphas)),
                           sharey=True, squeeze=False)
    xs = list(range(len(eps_all)))
    labels = [("∞" if np.isinf(e) else f"{e:g}") for e in eps_all]
    for i, al in enumerate(alphas):
        for j, form in enumerate(forms):
            for k, dk in part[(part.alpha == al) & (part.cost_form == form)].groupby("k"):
                dk = dk.sort_values("eps")
                ax[i][j].plot(xs, dk.n_join / dk.n_pairs, marker="o", label=f"k = {k:g}")
            ax[i][j].set_title(f"α = {al:g}, c = {form}")
            ax[i][j].set_xticks(xs, labels)
            ax[i][j].set_ylim(-0.02, 1.02)
            if i == len(alphas) - 1:
                ax[i][j].set_xlabel("ε (∞ = không DP)")
            if j == 0:
                ax[i][j].set_ylabel("tỉ lệ cặp (ngân hàng, seed) có U > 0")
    ax[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "e6_participation.png", dpi=150)
    fig.savefig(fig_dir / "e6_participation.pdf")
    print("\nĐã ghi e6_participation.csv, e6_best_choice.csv, e6_bank_gain_mean.csv và hình e6_participation")


if __name__ == "__main__":
    main()
