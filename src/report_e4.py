"""Báo cáo E4 (MIA): bảng tổng hợp và hình từ results/e4_mia.csv, e4_mia_roc.csv, e3_v2_runs.csv.

    python src/report_e4.py [--smoke]

Ra: results/e4_mia_summary.csv      mean ± std qua seed (scope pooled: CI t 95 %, 4 bậc tự do)
    results/e4_fraud_vs_legit.csv   hiệu AUC(gian lận) − AUC(hợp lệ), cặp theo (alpha, mode, seed)
    results/e4_tradeoff.csv         AUPRC E3 v2 (test toàn cục, vòng cuối) và AUC tấn công
    figures/e4_eps_auc.*            Hình 1: eps so với AUC tấn công, gian lận / hợp lệ, mỗi alpha một đường
    figures/e4_tradeoff.*           Hình 2: AUPRC so với AUC tấn công, mỗi điểm một mức eps
    figures/e4_roc_{all,fraud}.*    ROC thang log, kèm cận DP TPR = e^eps·FPR + delta
"""
import argparse
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from data import ROOT  # noqa: E402
from report_e2 import INK, MUTED, style  # noqa: E402

COLOR = {1.0: "#f47230", 0.1: "#00b894"}  # cùng màu alpha với E2/E3
MARKER = {1.0: "o", 0.1: "s"}
MODES = ["off300", "clip_only", "8", "4", "2", "1", "0.5"]  # off100 (mốc E1) chỉ có trong bảng
LABEL = {"off300": "không DP\n300 vòng", "clip_only": "chỉ cắt\n(ε = ∞)", "off100": "không DP\n100 vòng (E1)"}
# vị trí nhãn ở Hình 2 cho các điểm sát nhau (điểm ảnh)
NUDGE = {(1.0, "off300"): (-50, 4), (1.0, "8"): (-28, 4), (1.0, "4"): (-28, -9)}
FINITE = ["8", "4", "2", "1", "0.5"]
DELTA = 1e-6
METRICS = ["auc", "tpr_at_fpr_0.01", "tpr_at_fpr_0.001", "advantage"]


def lab(m):
    return LABEL.get(m, m.replace(".", ","))


def tci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return math.nan, math.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def null_se(n1, n2):
    """Sai số chuẩn của AUC khi tấn công không hơn đoán mò (Mann–Whitney, không ties)."""
    return math.sqrt((n1 + n2 + 1) / (12 * n1 * n2))


def summary(d):
    rows = []
    for (scope, al, mode, g, att), s in d.groupby(["scope", "alpha", "mode", "group", "attack"]):
        r = {"scope": scope, "alpha": al, "mode": mode, "group": g, "attack": att,
             "n_runs": s.run_id.nunique(), "n_member_mean": s.n_member.mean(),
             "n_member_min": s.n_member.min()}
        for m in METRICS:
            r[f"{m}_mean"], r[f"{m}_std"] = s[m].mean(), s[m].std()
        if scope == "pooled":
            r["auc_ci_low"], r["auc_ci_high"] = tci(s.auc)
            r["ci_contains_0.5"] = r["auc_ci_low"] <= 0.5 <= r["auc_ci_high"]
            r["auc_null_se"] = np.mean([null_se(a, b) for a, b in zip(s.n_member, s.n_nonmember)])
        r["eps_lb_max"] = s.eps_lb.max()
        r["n_violation"] = int(s.bound_violation.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def order(df):
    allm = ["off100", *MODES]
    return df.assign(_o=df["mode"].map(allm.index)).sort_values(["scope", "alpha", "group", "attack", "_o"],
                                                                  ascending=[True, False, True, True, True]).drop(columns="_o")


def fraud_vs_legit(d):
    p = d[(d.scope == "pooled") & (d.attack == "loss") & d.group.isin(["fraud", "legit"])]
    w = p.pivot_table(index=["alpha", "mode", "seed"], columns="group", values="auc").reset_index()
    w["diff"] = w.fraud - w.legit
    b = d[(d.scope == "bank") & (d.attack == "loss") & d.group.isin(["fraud", "legit"])]
    wb = b.pivot_table(index=["alpha", "mode", "seed", "bank_id"], columns="group", values="auc").reset_index()
    wb["diff"] = wb.fraud - wb.legit
    rows = []
    for (al, mode), s in w.groupby(["alpha", "mode"]):
        lo, hi = tci(s["diff"])
        sb = wb[(wb.alpha == al) & (wb["mode"] == mode)]
        rows.append({"alpha": al, "mode": mode, "auc_fraud_mean": s.fraud.mean(), "auc_legit_mean": s.legit.mean(),
                     "diff_mean": s["diff"].mean(), "diff_std": s["diff"].std(), "diff_ci_low": lo, "diff_ci_high": hi,
                     "n_seed_fraud_higher": int((s["diff"] > 0).sum()), "n_seed": len(s),
                     "n_bank_seed_fraud_higher": int((sb["diff"] > 0).sum()), "n_bank_seed": int(sb["diff"].notna().sum())})
    return pd.DataFrame(rows)


def tradeoff(d, runs):
    p = d[(d.scope == "pooled") & (((d.attack == "loss") & d.group.isin(["fraud", "legit"]))
                                   | ((d.attack == "calibrated") & (d.group == "all")))]
    p = p.merge(runs[["run_id", "auprc"]], on="run_id", how="left")
    if p.auprc.isna().any():
        raise SystemExit("thiếu AUPRC E3 v2 cho một số run_id")
    return (p.groupby(["alpha", "mode", "group", "attack"])
            .agg(auprc_mean=("auprc", "mean"), auprc_std=("auprc", "std"),
                 attack_auc_mean=("auc", "mean"), attack_auc_std=("auc", "std"), n=("seed", "nunique"))
            .reset_index())


def save(fig, out_fig, name):
    out_fig.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_fig / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_eps_auc(sm, out_fig):
    s = sm[(sm.scope == "pooled") & (sm.attack == "loss")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, g, title in zip(axes, ["fraud", "legit"], ["Mẫu gian lận", "Mẫu hợp lệ"]):
        for al in (1.0, 0.1):
            e = s[(s.group == g) & (s.alpha == al)].set_index("mode").reindex(MODES)
            x = np.arange(len(MODES)) + (-0.08 if al == 1.0 else 0.08)
            ax.errorbar(x, e.auc_mean, yerr=e.auc_std, color=COLOR[al], marker=MARKER[al], ms=6, lw=2,
                        capsize=3, label=f"α = {al:g}")
        ax.axhline(0.5, color=MUTED, lw=1, ls="--")
        ax.text(-0.4, 0.5, "đoán mò", color=MUTED, fontsize=8, va="bottom")
        ax.axvline(1.5, color=MUTED, lw=0.6, ls=":")
        ax.set_xticks(range(len(MODES)), [lab(m) for m in MODES], fontsize=8)
        n = int(s[s.group == g].n_member_mean.mean())
        ax.set_title(f"{title}\n(~{n:,} thành viên + {n:,} không thành viên mỗi lần chạy)".replace(",", " "),
                     fontsize=10, color=INK)
        ax.set_xlabel(f"mức riêng tư (ε mỗi ngân hàng, δ = {DELTA:g})", color=INK)
        ax.set_xlim(-0.5, len(MODES) - 0.1)
        style(ax)
    axes[0].set_ylabel("AUC tấn công (ngưỡng loss, gộp 5 ngân hàng)", color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Hình 1. AUC tấn công membership inference theo ε (mean ± std qua 5 seed)", fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, out_fig, "e4_eps_auc")


def fig_tradeoff(t, out_fig):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, g, title in zip(axes, ["fraud", "legit"], ["Tấn công trên mẫu gian lận", "Tấn công trên mẫu hợp lệ"]):
        for al in (1.0, 0.1):
            e = t[(t.group == g) & (t.attack == "loss") & (t.alpha == al)].set_index("mode").reindex(MODES)
            ax.plot(e.attack_auc_mean, e.auprc_mean, color=COLOR[al], lw=1.2, alpha=0.6)
            ax.errorbar(e.attack_auc_mean, e.auprc_mean, xerr=e.attack_auc_std, yerr=e.auprc_std, color=COLOR[al],
                        marker=MARKER[al], ms=6, ls="none", capsize=2, elinewidth=0.8, label=f"α = {al:g}")
            for m, r in (e.iterrows() if g == "fraud" else []):
                txt = {"off300": "không DP", "clip_only": "chỉ cắt"}.get(m, f"ε={m.replace('.', ',')}")
                ax.annotate(txt, (r.attack_auc_mean, r.auprc_mean), xytext=NUDGE.get((al, m), (5, 3 if al == 1.0 else -11)),
                            textcoords="offset points",
                            fontsize=7, color=INK)
        ax.axvline(0.5, color=MUTED, lw=1, ls="--")
        ax.set_xlabel("AUC tấn công (rủi ro riêng tư, 0,5 = đoán mò)", color=INK)
        ax.set_title(title + ("" if g == "fraud" else "\n(cùng thứ tự điểm như ô trái)"), fontsize=10, color=INK)
        style(ax)
    axes[0].set_ylabel("AUPRC trên test toàn cục (E3 v2, vòng cuối)", color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Hình 2. Đánh đổi tiện ích – riêng tư (mean ± std qua 5 seed)", fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, out_fig, "e4_tradeoff")


def fig_roc(roc, group, attack, out_fig, name, title, n_non):
    """n_non: {run_id: số không thành viên}; bỏ phần FPR < 1/n (dưới độ phân giải của mẫu)."""
    cols = ["off300", *FINITE]
    fig, axes = plt.subplots(2, len(cols), figsize=(2.3 * len(cols), 5), sharex=True, sharey=True)
    f = np.logspace(-5, 0, 200)
    for i, al in enumerate((1.0, 0.1)):
        for j, mode in enumerate(cols):
            ax = axes[i, j]
            s = roc[(roc.alpha == al) & (roc["mode"] == mode) & (roc.group == group) & (roc.attack == attack)
                    & (roc.fpr > 0)]
            for _, c in s.groupby("seed"):
                c = c[c.fpr >= 1 / n_non[c.run_id.iloc[0]]]
                ax.plot(c.fpr, c.tpr.where(c.tpr > 0), color=COLOR[al], lw=0.9, alpha=0.8)
            ax.plot(f, f, color=MUTED, lw=0.8, ls=":")
            if mode in FINITE:
                e = float(mode)
                ax.plot(f, np.minimum(np.exp(e) * f + DELTA, 1), color=INK, lw=1.2, ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(1e-5, 1)
            ax.set_ylim(1e-5, 1.05)
            ax.set_title(f"{lab(mode).replace(chr(10), ' ')}" if mode not in FINITE else f"ε = {mode.replace('.', ',')}",
                         fontsize=9, color=INK)
            style(ax)
            if j == 0:
                ax.set_ylabel(f"α = {al:g}\nTPR", color=INK)
            if i == 1:
                ax.set_xlabel("FPR", color=INK)
    axes[0, 1].plot([], [], color=INK, ls="--", label="cận DP: e^ε·FPR + δ")
    axes[0, 1].plot([], [], color=MUTED, ls=":", label="đoán mò")
    axes[0, 1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, out_fig, name)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    res = ROOT / "results" / ("smoke" if a.smoke else "")
    out_fig = ROOT / "figures" / ("smoke" if a.smoke else "")
    d = pd.read_csv(res / "e4_mia.csv", dtype={"mode": str})
    roc = pd.read_csv(res / "e4_mia_roc.csv", dtype={"mode": str})
    runs = pd.read_csv(ROOT / "results" / "e3_v2_runs.csv")

    sm = order(summary(d))
    sm.to_csv(res / "e4_mia_summary.csv", index=False)
    fl = fraud_vs_legit(d)
    fl.to_csv(res / "e4_fraud_vs_legit.csv", index=False)
    tr = tradeoff(d, runs)
    tr.to_csv(res / "e4_tradeoff.csv", index=False)

    fig_eps_auc(sm, out_fig)
    fig_tradeoff(tr, out_fig)
    for g, att, name, what in (("all", "calibrated", "e4_roc_all", "hiệu chỉnh theo lớp, mọi mẫu"),
                               ("fraud", "loss", "e4_roc_fraud", "ngưỡng loss, chỉ mẫu gian lận")):
        q = d[(d.scope == "pooled") & (d.group == g) & (d.attack == att)]
        fig_roc(roc, g, att, out_fig, name,
                f"ROC tấn công ({what}, gộp 5 ngân hàng), mỗi đường một seed; chỉ vẽ FPR ≥ 1/n",
                dict(zip(q.run_id, q.n_nonmember)))

    show = sm[sm.scope == "pooled"][["alpha", "mode", "group", "attack", "n_member_mean", "auc_mean", "auc_std",
                                     "auc_ci_low", "auc_ci_high", "auc_null_se", "tpr_at_fpr_0.01_mean",
                                     "tpr_at_fpr_0.001_mean", "advantage_mean", "advantage_std", "eps_lb_max",
                                     "n_violation"]]
    with pd.option_context("display.width", 250, "display.precision", 4, "display.max_rows", 200):
        print(show.to_string(index=False))
        print("\nGian lận − hợp lệ (AUC, ngưỡng loss, pooled):\n" + fl.to_string(index=False))
        print("\nĐánh đổi:\n" + tr.to_string(index=False))
    print(f"\nVi phạm cận DP có ý nghĩa (mọi scope): {int(d.bound_violation.sum())}")


if __name__ == "__main__":
    main()
