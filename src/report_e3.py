"""Bảng và hình của E3. Chạy sau run_e3.py:  python src/report_e3.py [--smoke]

Mọi số là mô hình VÒNG CUỐI, AUPRC trên test toàn cục (chính) và theo ngân hàng (phụ).
collapsed = AUPRC <= 2 x tỉ lệ gian lận của test toàn cục; KHÔNG loại khỏi trung bình.

Bảng: results/e3_summary.csv, e3_collapse.csv, e3_vs_local.csv, e3_monotonic_check.csv,
      e3_clip_summary.csv (tỉ lệ gradient bị cắt), e3_sens_summary.csv (phụ lục độ nhạy C).
Hình: figures/e3_eps_auprc, e3_eps_worst_bank, e3_sigma_vs_n, e3_sens_clip (.pdf + .png).
"""
import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from data import ROOT  # noqa: E402
from report_e1 import main_runs  # noqa: E402
from report_e2 import INK, MUTED, style  # noqa: E402

EPS = [8.0, 4.0, 2.0, 1.0, 0.5]
PART1, PART2 = ["off", "clip_only", "8", "4"], ["2", "1", "0.5"]
ALPHAS = [1.0, 0.1]
COLOR = {1.0: "#f47230", 0.1: "#00b894"}  # cùng màu alpha với hình E2
EPS_COLOR = {8.0: "#1b4f9c", 4.0: "#257de0", 2.0: "#7a5cc9", 1.0: "#d1458f", 0.5: "#e0712c"}
E1_LR, E1_BATCH = 0.001, 512


def mode_label(r) -> str:
    if r.dp_mode == "dp":
        return f"{r.target_epsilon:g}"
    if r.dp_mode == "clip_only":
        return "clip_only"
    return "off" if (r.lr, r.batch_size) == (E1_LR, E1_BATCH) else "off_same_batch"


def load(res, name="e3"):
    runs = pd.read_csv(res / f"{name}_runs.csv")
    bank = pd.read_csv(res / f"{name}_per_bank.csv")
    # dp_mode chỉ có trong file theo ngân hàng (schema CSV chính không đổi)
    runs = runs.merge(bank.groupby("run_id").dp_mode.first(), on="run_id")
    runs["target_epsilon"] = pd.to_numeric(runs.target_epsilon, errors="coerce")
    runs["mode"] = [mode_label(r) for r in runs.itertuples()]
    worst = bank.dropna(subset=["auprc"]).sort_values("auprc").groupby("run_id").first()
    runs = runs.join(worst[["auprc", "bank_id", "n_fraud_test", "ci_low", "ci_high"]]
                     .add_prefix("worst_bank_"), on="run_id")
    return runs, bank


def local_mlp(variant="min20") -> pd.DataFrame:
    """MLP local-only của E1: trung bình 5 ngân hàng trong mỗi seed (như bảng E2)."""
    r = main_runs(pd.read_csv(ROOT / "results" / "e1_runs.csv"))
    r = r[(r.setting == "local") & (r.model == "mlp") & (r.variant == variant)]
    return r.groupby(["alpha", "seed"]).auprc.mean().rename("local_auprc").reset_index()


def central(variant="min20") -> dict:
    r = main_runs(pd.read_csv(ROOT / "results" / "e1_runs.csv"))
    c = r[(r.setting == "central") & (r.variant == variant)]
    return c.groupby("model").auprc.mean().to_dict()


def ms(x) -> str:
    return f"{np.mean(x):.4f} ± {np.std(x, ddof=1):.4f}" if len(x) > 1 else f"{np.mean(x):.4f}"


def summary(runs) -> pd.DataFrame:
    rows = []
    for (al, mode), g in runs.groupby(["alpha", "mode"]):
        rows.append({"alpha": al, "mode": mode, "n_runs": len(g), "n_collapsed": int(g.collapsed.sum()),
                     "auprc": ms(g.auprc), "worst_bank_auprc": ms(g.worst_bank_auprc),
                     "recall": ms(g.recall), "eps_actual_max": g.eps_actual_max.max(),
                     "auprc_mean": g.auprc.mean(), "auprc_std": g.auprc.std(ddof=1),
                     "worst_mean": g.worst_bank_auprc.mean(), "worst_std": g.worst_bank_auprc.std(ddof=1)})
    order = {m: i for i, m in enumerate(["off", "off_same_batch", "clip_only"] + [f"{e:g}" for e in EPS])}
    return pd.DataFrame(rows).sort_values(["alpha", "mode"], key=lambda s: s.map(order) if s.name == "mode" else -s)


def xpos(mode):
    """Trục x: epsilon thang log; clip_only và off ở mép phải."""
    return {"clip_only": 16.0, "off": 32.0, "off_same_batch": 32.0}.get(mode) or float(mode)


def eps_plot(sm, col, ylabel, name, title, refs, out_fig):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for al in ALPHAS:
        d = sm[(sm.alpha == al) & (sm["mode"] != "off_same_batch")].copy()
        d["x"] = d["mode"].map(xpos)
        d = d.sort_values("x")
        e, edge = d[d.x < 11], d[d.x >= 11]  # đường liền chỉ nối các điểm epsilon hữu hạn
        ax.errorbar(e.x, e[f"{col}_mean"], yerr=e[f"{col}_std"], color=COLOR[al], lw=2, marker="o",
                    ms=4, capsize=3, label=f"FedAvg + DP, α = {al:g}")
        ax.errorbar(edge.x, edge[f"{col}_mean"], yerr=edge[f"{col}_std"], color=COLOR[al], lw=1,
                    ls=":", marker="D", ms=4, capsize=3)
    for label, y, color, ls in refs:
        ax.axhline(y, color=color, lw=1, ls=ls)
        ax.annotate(label, (0.42, y), xytext=(0, -3), textcoords="offset points", fontsize=7.5,
                    color=color, va="top")
    ax.set_xscale("log")
    ax.set_xticks(EPS[::-1] + [16, 32])
    ax.set_xticklabels([f"{e:g}" for e in EPS[::-1]] + ["clip\nonly", "off\n(∞)"])
    ax.axvline(11.3, color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(0.4, 40)
    style(ax)
    ax.set_xlabel("ε (mỗi ngân hàng, δ = 1e-6)", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    out_fig.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_fig / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def sigma_plot(bank, runs, out_fig):
    d = bank[bank.dp_mode == "dp"].merge(runs[["run_id", "alpha"]], on="run_id")
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for e in EPS:
        g = d[np.isclose(d.target_epsilon, e)]
        ax.scatter(g.n_train, g.noise_multiplier, s=14, color=EPS_COLOR[e], alpha=0.8,
                   label=f"ε = {e:g}", edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax)
    ax.set_xlabel("n_i (số mẫu train của ngân hàng)", color=INK)
    ax.set_ylabel("σ_i (noise multiplier)", color=INK)
    ax.set_title("Cùng ε, ngân hàng nhỏ cần σ lớn hơn nhiều", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for ext in ("pdf", "png"):
        fig.savefig(out_fig / f"e3_sigma_vs_n.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def vs_local(runs) -> pd.DataFrame:
    """Hiệu cặp theo seed: FedAvg+DP − MLP local trung bình, CI 95% t qua seed."""
    loc = local_mlp()
    rows = []
    for (al, mode), g in runs[runs["mode"].isin([f"{e:g}" for e in EPS] + ["clip_only", "off"])].groupby(["alpha", "mode"]):
        m = g.merge(loc, on=["alpha", "seed"])
        d = m.auprc - m.local_auprc
        n = len(d)
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({"alpha": al, "mode": mode, "n_seed": n, "diff_mean": d.mean(),
                     "ci_low": d.mean() - half, "ci_high": d.mean() + half,
                     "wins": int((d > 0).sum()), "local_mean": m.local_auprc.mean()})
    return pd.DataFrame(rows)


def smallest_eps(vl) -> pd.DataFrame:
    out = []
    for al in ALPHAS:
        d = vl[(vl.alpha == al) & vl["mode"].isin([f"{e:g}" for e in EPS])].copy()
        d["eps"] = d["mode"].astype(float)
        mean_ok = d[d.diff_mean > 0].eps.min()
        ci_ok = d[d.ci_low > 0].eps.min()
        out.append({"alpha": al, "smallest_eps_mean_better": mean_ok,
                    "smallest_eps_ci_above_0": ci_ok})
    return pd.DataFrame(out)


def monotonic(runs, col="auprc") -> pd.DataFrame:
    """AUPRC không được tăng khi epsilon giảm. Mọi lần tăng đều được liệt kê, kèm hiệu cặp theo
    seed và p (t cặp) để biết có nằm trong nhiễu giữa các seed hay không."""
    seq = ["off", "clip_only"] + [f"{e:g}" for e in EPS]
    rows = []
    for al in ALPHAS:
        a = runs[runs.alpha == al].pivot_table(index="seed", columns="mode", values=col)
        for hi, lo in zip(seq, seq[1:]):
            if hi not in a or lo not in a:
                continue
            d = (a[lo] - a[hi]).dropna()
            p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else np.nan
            rows.append({"metric": col, "alpha": al, "from": hi, "to": lo, "diff_mean": d.mean(),
                         "diff_std": d.std(ddof=1), "seeds_up": int((d > 0).sum()), "p": p,
                         "increase": d.mean() > 0,
                         "verdict": ("ok" if d.mean() <= 0 else
                                     "tăng trong nhiễu" if (p > 0.05 or np.isnan(p)) else "TĂNG CÓ Ý NGHĨA")})
    return pd.DataFrame(rows)


def clip_summary(res, runs) -> pd.DataFrame:
    """Tỉ lệ gradient từng mẫu bị cắt, gộp 5 ngân hàng trong một lần chạy, ở vòng 1 và vòng cuối;
    rồi mean ± std qua seed."""
    c = pd.read_csv(res / "e3_clip.csv").merge(runs[["run_id", "alpha", "seed", "mode", "rounds"]],
                                               on="run_id")
    rows = []
    for which, sel in (("first", c["round"] == 1), ("last", c["round"] == c["rounds"])):
        g = c[sel].groupby(["alpha", "mode", "seed"])[["n_fraud", "n_fraud_clipped", "n_legit",
                                                      "n_legit_clipped"]].sum()
        g = g.assign(fraud=g.n_fraud_clipped / g.n_fraud, legit=g.n_legit_clipped / g.n_legit)
        for (al, mode), h in g.groupby(level=["alpha", "mode"]):
            rows.append({"alpha": al, "mode": mode, "round": which,
                         "frac_fraud_clipped": ms(h.fraud), "frac_legit_clipped": ms(h.legit),
                         "fraud_mean": h.fraud.mean(), "legit_mean": h.legit.mean()})
    order = {m: i for i, m in enumerate(["clip_only"] + [f"{e:g}" for e in EPS])}
    return pd.DataFrame(rows).sort_values(["round", "alpha", "mode"], ascending=[True, False, True],
                                          key=lambda x: x.map(order) if x.name == "mode" else x)


def sensitivity(res, runs, out_fig):
    """Phụ lục: cùng lr/batch, C = 3 so với C = 1 (cấu hình chính), alpha = 1. KHÔNG phải cấu hình chính."""
    path = res / "e3_sens_runs.csv"
    if not path.exists():
        return None
    sens, _ = load(res, "e3_sens")
    c3 = sens.max_grad_norm.iloc[0]
    main_ = runs[runs["mode"].isin([f"{e:g}" for e in EPS])]
    rows = []
    for al in sorted(sens.alpha.unique(), reverse=True):
        for e in EPS:
            a = main_[(main_.alpha == al) & (main_["mode"] == f"{e:g}")].set_index("seed").auprc
            b = sens[(sens.alpha == al) & np.isclose(sens.target_epsilon, e)].set_index("seed").auprc
            if not len(b):
                continue
            d = (b - a).dropna()
            rows.append({"alpha": al, "eps": e, "auprc_C1": ms(a), "auprc_C3": ms(b),
                         "diff_C3_minus_C1": ms(d) if len(d) else np.nan, "C3_wins": int((d > 0).sum()),
                         "n_seed": len(d), "m1": a.mean(), "s1": a.std(ddof=1), "m3": b.mean(),
                         "s3": b.std(ddof=1)})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for al, g in t.groupby("alpha"):
        ax.errorbar(g.eps, g.m1, yerr=g.s1, color=COLOR.get(al, INK), lw=2, marker="o", ms=4,
                    capsize=3, label=f"C = 1 (chính), α = {al:g}")
        ax.errorbar(g.eps * 1.06, g.m3, yerr=g.s3, color=COLOR.get(al, INK), lw=1.5, ls="--",
                    marker="s", ms=4, capsize=3, mfc="white", label=f"C = {c3:g}, α = {al:g}")
    ax.set_xscale("log")
    ax.set_xticks(EPS[::-1])
    ax.set_xticklabels([f"{e:g}" for e in EPS[::-1]])
    style(ax)
    ax.set_xlabel("ε (δ = 1e-6)", color=INK)
    ax.set_ylabel("AUPRC test toàn cục", color=INK)
    ax.set_title("Phụ lục – độ nhạy theo C (không phải cấu hình chính)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(out_fig / f"e3_sens_clip.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return t


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    res = ROOT / "results" / ("smoke" if a.smoke else "")
    fig_dir = ROOT / "figures" / ("smoke" if a.smoke else "")

    from fed import bank_data, prepare  # nạp dữ liệu chỉ để lấy tỉ lệ gian lận của test toàn cục
    from config import load_config
    run = load_config(ROOT / "configs" / "e1.yaml")["run"] | {"alpha": 1.0, "variant": "min20", "seed": 0}
    rate = float(bank_data(prepare(run)[0])[3][1].mean())

    runs, bank = load(res)
    runs["collapsed"] = runs.auprc <= 2 * rate
    runs[["run_id", "alpha", "seed", "mode", "auprc", "collapsed"]].sort_values(
        ["alpha", "mode", "seed"]).to_csv(res / "e3_collapse.csv", index=False)
    print(f"Tỉ lệ gian lận test toàn cục {rate:.5f}; ngưỡng sụp AUPRC <= {2 * rate:.5f}")
    print(f"Số lần sụp: {int(runs.collapsed.sum())}/{len(runs)}")

    sm = summary(runs)
    sm.to_csv(res / "e3_summary.csv", index=False, encoding="utf-8-sig")
    cols = ["alpha", "mode", "n_runs", "n_collapsed", "auprc", "worst_bank_auprc", "recall", "eps_actual_max"]
    for title, part in (("Phần 1", PART1 + ["off_same_batch"]), ("Phần 2", PART2)):
        print(f"\n{title}\n" + sm[sm["mode"].isin(part)][cols].to_string(index=False))

    c = central()
    loc = local_mlp().groupby("alpha").local_auprc.mean()
    refs = [("MLP tập trung", c["mlp"], "#555555", "--"), ("XGBoost tập trung", c["xgboost"], "#222222", "-."),
            *[(f"MLP local, α = {al:g}", loc[al], COLOR[al], ":") for al in ALPHAS]]
    eps_plot(sm, "auprc", "AUPRC test toàn cục (vòng cuối)", "e3_eps_auprc",
             "E3: ε – AUPRC, min20, mean ± std qua 5 seed", refs, fig_dir)
    eps_plot(sm, "worst", "AUPRC của ngân hàng tệ nhất", "e3_eps_worst_bank",
             "E3: ngân hàng tệ nhất (test riêng), min20", [], fig_dir)
    sigma_plot(bank, runs, fig_dir)

    vl = vs_local(runs)
    vl.to_csv(res / "e3_vs_local.csv", index=False)
    print("\nFedAvg+DP − MLP local (cặp theo seed, CI 95% t)\n" + vl.round(4).to_string(index=False))
    print("\nε nhỏ nhất mà FedAvg+DP vẫn hơn MLP local\n" + smallest_eps(vl).to_string(index=False))

    cs = clip_summary(res, runs)
    cs.to_csv(res / "e3_clip_summary.csv", index=False, encoding="utf-8-sig")
    print("\nTỉ lệ gradient bị cắt (C của cấu hình chính), gộp 5 ngân hàng\n"
          + cs.drop(columns=["fraud_mean", "legit_mean"]).to_string(index=False))

    st = sensitivity(res, runs, fig_dir)
    if st is not None:
        st.to_csv(res / "e3_sens_summary.csv", index=False, encoding="utf-8-sig")
        print("\nPhụ lục độ nhạy theo C\n" + st.drop(columns=["m1", "s1", "m3", "s3"]).to_string(index=False))

    mono = pd.concat([monotonic(runs), monotonic(runs, "worst_bank_auprc")], ignore_index=True)
    mono.to_csv(res / "e3_monotonic_check.csv", index=False)
    print("\nKiểm tra đơn điệu (AUPRC khi ε giảm)\n" + mono.round(4).to_string(index=False))
    bad = mono[mono.verdict != "ok"]
    if len(bad):
        print(f"\nCHÚ Ý: {len(bad)} chỗ AUPRC tăng khi ε giảm (xem bảng trên)")


if __name__ == "__main__":
    main()
