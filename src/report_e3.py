"""Bảng và hình của E3. Chạy sau run_e3.py:
    python src/report_e3.py [--smoke]                       # v2 (configs/e3.yaml)
    python src/report_e3.py --config configs/e3_v1.yaml     # v1

Mọi file mang tiền tố `name` của config ({name} = e3_v1, e3_v2). Mọi số là mô hình VÒNG CUỐI, AUPRC trên test toàn cục (chính) và theo ngân hàng (phụ).
collapsed = AUPRC <= 2 x tỉ lệ gian lận của test toàn cục; KHÔNG loại khỏi trung bình.

Bảng: results/{name}_summary.csv, _collapse, _vs_local, _bank_gain, _monotonic_check, _clip_summary (tỉ lệ
      gradient bị cắt), _sens_summary (phụ lục độ nhạy C), _tuning_summary (nếu có tinh chỉnh
      nhiều seed), _plateau, _val_test_by_round.
      _vs_local / _bank_gain so với MLP local 100 epoch (mốc chính); các mốc khác cùng tên thêm hậu tố
      (COMPARATORS): _ep300, _earlystop (phụ lục), _xgb_local, _local_best, _e5_single (v({i}) của E5, chỉ ULB).
      _vs_local có p (t cặp qua seed) và p_holm (Holm qua alpha trong cùng mode).
Hình: figures/{name}_eps_auprc, _eps_worst_bank, _sigma_vs_n, _by_round (AUPRC TEST theo vòng, chỉ để mô tả),
      _by_round_val (AUPRC VAL theo vòng, mọi ô alpha × mode), _tuning_by_round, _sens_clip (.pdf + .png).
      Chỉ có kết quả tinh chỉnh thì chỉ in phần đó.
"""
import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import local_baseline as lb  # noqa: E402
from data import ROOT  # noqa: E402
from report_e1 import main_runs  # noqa: E402
from report_e2 import INK, MUTED, style  # noqa: E402
from report_fl_vs_local import holm  # noqa: E402

EPS = [8.0, 4.0, 2.0, 1.0, 0.5]
PART1, PART2 = ["off", "clip_only", "8", "4"], ["2", "1", "0.5"]
ALPHAS = [1.0, 0.1]
COLOR = {1.0: "#f47230", 0.1: "#00b894"}  # cùng màu alpha với hình E2
EPS_COLOR = {8.0: "#1b4f9c", 4.0: "#257de0", 2.0: "#7a5cc9", 1.0: "#d1458f", 0.5: "#e0712c"}
E1 = (0.001, 512, 100)  # (lr, batch, rounds) của FedAvg E1; main() đọc lại từ e1.yaml
P = "e3"          # tiền tố file, đặt trong main() từ config
E1_RUNS = "e1_runs.csv"  # mốc E1 (tập trung), đặt trong main() từ cfg["e1_runs"]
BASELINE_RUNS = "e1_runs.csv"  # MLP tập trung, từ cfg["baseline_runs"] (mặc định = e1_runs)
LOCAL_DS = "ulb"  # dataset của mốc local (src/local_baseline.py), đặt trong main() từ cfg["run"]["dataset"]
# Mốc so sánh với FL: các bản MLP local (src/local_baseline.py) và XGBoost local (dòng local/xgboost của
# e1_runs). Bản chính = lb.MAIN (MLP local 100 epoch). Hậu tố file của từng mốc:
COMPARATORS = {lb.MAIN: "", "ep300": "_ep300", "earlystop": "_earlystop", "xgboost": "_xgb_local",
               "best": "_local_best", "e5_single": "_e5_single"}
DELTA = "1e-6"    # nhãn delta trên hình, đặt trong main() từ config


def mode_label(r) -> str:
    if r.dp_mode == "dp":
        return f"{r.target_epsilon:g}"
    if r.dp_mode == "clip_only":
        return "clip_only"
    return "off" if (r.lr, r.batch_size, r.rounds) == E1 else "off_same_cfg"


def load(res, name=None):
    name = name or P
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


def read_e1(name: str) -> pd.DataFrame:
    """Kết quả E1. main_runs (MLP tập trung -> bản dừng sớm của ULB) CHỈ áp cho e1_runs.csv của ULB."""
    r = pd.read_csv(ROOT / "results" / name)
    return main_runs(r) if name == "e1_runs.csv" else r


def local_rows(variant="min20", comparator=lb.MAIN) -> pd.DataFrame:
    """Dòng local-only của mốc `comparator` (một bản MLP local, hoặc "xgboost")."""
    if comparator == "xgboost":
        r = pd.read_csv(ROOT / "results" / E1_RUNS)
        return r[(r.setting == "local") & (r.model == "xgboost") & (r.variant == variant)]
    if comparator == "e5_single":  # v({i}) của E5, chỉ ULB
        r = lb.e5_single()
        return r[r.variant == variant]
    return lb.runs(LOCAL_DS, comparator, variant)


def has_comparator(comp) -> bool:
    if comp == "xgboost":
        return True
    if comp == "e5_single":
        return LOCAL_DS == "ulb" and (ROOT / "results" / "e5_coalitions.csv").exists()
    return comp in lb.available(LOCAL_DS)


def local_mlp(variant="min20", comparator=lb.MAIN) -> pd.DataFrame:
    """Mốc local (mặc định MLP local bản chính): trung bình 5 ngân hàng trong mỗi seed (như bảng E2)."""
    r = local_rows(variant, comparator)
    return r.groupby(["alpha", "seed"]).auprc.mean().rename("local_auprc").reset_index()


def local_mlp_banks(variant="min20", comparator=lb.MAIN) -> pd.DataFrame:
    """Mốc local theo TỪNG ngân hàng, AUPRC trên test toàn cục (như gain_global của E2)."""
    r = local_rows(variant, comparator)
    return r[["alpha", "seed", "bank", "auprc"]].rename(columns={"bank": "bank_id", "auprc": "local_auprc_global"})


def local_banks_own(variant="min20", comparator=lb.MAIN) -> pd.DataFrame:
    """Mốc local theo từng ngân hàng, AUPRC trên test RIÊNG của ngân hàng đó (NaN nếu test riêng không có
    gian lận; e5_single không có số này)."""
    r = local_rows(variant, comparator)
    if comparator == "e5_single":
        return r[["alpha", "seed", "bank"]].rename(columns={"bank": "bank_id"}).assign(local_auprc_own=np.nan)
    if comparator == "xgboost":
        pb = pd.read_csv(ROOT / "results" / E1_RUNS.replace("_runs", "_per_bank"))
    else:
        pb = lb.per_bank(LOCAL_DS, comparator)
    m = r[["run_id", "alpha", "seed", "bank"]].merge(pb[["run_id", "bank_id", "auprc"]], on="run_id")
    m = m[m.bank == m.bank_id]
    return m[["alpha", "seed", "bank_id", "auprc"]].rename(columns={"auprc": "local_auprc_own"})


def bank_gain(runs, comparator=lb.MAIN, bank=None) -> pd.DataFrame:
    """gain_global theo định nghĩa E2: AUPRC (test toàn cục) của mô hình FL − AUPRC (test toàn cục) của
    mốc local (mặc định MLP local bản chính) của từng ngân hàng, mỗi (ngân hàng, seed) một cặp.
    Có `bank` (file theo ngân hàng của E3) thì thêm gain_own = AUPRC FL − AUPRC local trên test RIÊNG của
    ngân hàng (cột thêm ở cuối; số mô tả, test riêng rất nhiễu, NaN nếu test riêng không có gian lận)."""
    modes = [f"{e:g}" for e in EPS] + ["clip_only", "off", "off_same_cfg"]
    g = runs[runs["mode"].isin(modes)][["run_id", "alpha", "seed", "mode", "auprc"]]
    g = g.rename(columns={"auprc": "fl_auprc_global"}).merge(local_mlp_banks(comparator=comparator),
                                                             on=["alpha", "seed"])
    g["gain_global"] = g.fl_auprc_global - g.local_auprc_global
    if bank is not None:
        fo = bank[["run_id", "bank_id", "auprc"]].rename(columns={"auprc": "fl_auprc_own"})
        g = g.merge(fo, on=["run_id", "bank_id"], how="left").merge(
            local_banks_own(comparator=comparator), on=["alpha", "seed", "bank_id"], how="left")
        g["gain_own"] = g.fl_auprc_own - g.local_auprc_own
    return g.sort_values(["alpha", "mode", "seed", "bank_id"], ascending=[False, True, True, True])


def central(variant="min20") -> dict:
    r = read_e1(E1_RUNS)
    c = r[(r.setting == "central") & (r.variant == variant)]
    out = c.groupby("model").auprc.mean().to_dict()
    if BASELINE_RUNS != E1_RUNS:  # MLP tập trung lấy từ baseline_runs (Sparkov: trần 100 epoch)
        b = read_e1(BASELINE_RUNS)
        out["mlp"] = b[(b.setting == "central") & (b.model == "mlp") & (b.variant == variant)].auprc.mean()
    return out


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
    order = {m: i for i, m in enumerate(["off", "off_same_cfg", "clip_only"] + [f"{e:g}" for e in EPS])}
    return pd.DataFrame(rows).sort_values(["alpha", "mode"], key=lambda s: s.map(order) if s.name == "mode" else -s)


def xpos(mode):
    """Trục x: epsilon thang log; clip_only và off ở mép phải."""
    return {"clip_only": 16.0, "off": 32.0, "off_same_cfg": 32.0}.get(mode) or float(mode)


def eps_plot(sm, col, ylabel, name, title, refs, out_fig):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for al in ALPHAS:
        d = sm[sm.alpha == al].copy()
        same = d[d["mode"] == "off_same_cfg"]
        d = d[d["mode"] != "off_same_cfg"]
        d["x"] = d["mode"].map(xpos)
        d = d.sort_values("x")
        e, edge = d[d.x < 11], d[d.x >= 11]  # đường liền chỉ nối các điểm epsilon hữu hạn
        if len(same):  # mốc off cùng (rounds, lr) với cấu hình DP: rỗng ruột, lệch phải một chút
            ax.errorbar([32 * 1.12], same[f"{col}_mean"], yerr=same[f"{col}_std"], color=COLOR[al],
                        lw=1, marker="D", ms=4, capsize=3, mfc="white", ls="none")
        ax.errorbar(e.x, e[f"{col}_mean"], yerr=e[f"{col}_std"], color=COLOR[al], lw=2, marker="o",
                    ms=4, capsize=3, label=f"FedAvg + DP, α = {al:g}")
        ax.errorbar(edge.x, edge[f"{col}_mean"], yerr=edge[f"{col}_std"], color=COLOR[al], lw=1,
                    ls=":", marker="D", ms=4, capsize=3)
    if (sm["mode"] == "off_same_cfg").any():
        ax.plot([], [], marker="D", ms=4, mfc="white", color=MUTED, ls="none",
                label="off cùng (rounds, lr) với DP")
    for label, y, color, ls in refs:
        ax.axhline(y, color=color, lw=1, ls=ls)
        ax.annotate(label, (0.42, y), xytext=(0, -3), textcoords="offset points", fontsize=7.5,
                    color=color, va="top")
    ax.set_xscale("log")
    ax.set_xticks(EPS[::-1] + [16, 32])
    ax.set_xticklabels([f"{e:g}" for e in EPS[::-1]] + ["clip\nonly", "off\n(∞)"])
    ax.axvline(11.3, color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(0.4, 44)
    style(ax)
    ax.set_xlabel(f"ε (mỗi ngân hàng, δ = {DELTA})", color=INK)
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
        fig.savefig(out_fig / f"{P}_sigma_vs_n.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def vs_local(runs, comparator=lb.MAIN) -> pd.DataFrame:
    """So với mốc local `comparator` (mặc định MLP local bản chính), hai cách:
    (a) hiệu cặp theo seed: FedAvg+DP − trung bình MLP local của 5 ngân hàng, CI 95% t qua seed (n−1 bậc tự do);
    (b) gain_global như E2: mỗi (ngân hàng, seed) một cặp; đếm số cặp > 0, nhỏ nhất, trung vị.
    Trung bình của (b) bằng đúng hiệu trung bình của (a) (5 ngân hàng cân bằng nhau trong mỗi seed).
    Không tính CI t trên 25 cặp: 5 ngân hàng cùng seed dùng chung một mô hình FL nên không độc lập.
    p: t cặp qua seed (hai phía); p_holm: Holm qua các mức alpha trong cùng mode."""
    loc = local_mlp(comparator=comparator)
    bg = bank_gain(runs, comparator)
    rows = []
    for (al, mode), g in runs[runs["mode"].isin([f"{e:g}" for e in EPS] + ["clip_only", "off", "off_same_cfg"])].groupby(["alpha", "mode"]):
        m = g.merge(loc, on=["alpha", "seed"])
        d = m.auprc - m.local_auprc
        n = len(d)
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        p = stats.ttest_1samp(d, 0).pvalue if n > 1 else np.nan
        b = bg[(bg.alpha == al) & (bg["mode"] == mode)].gain_global
        if not np.isclose(b.mean(), d.mean()):
            raise SystemExit(f"gain_global trung bình lệch hiệu theo seed ở alpha={al}, {mode}")
        rows.append({"alpha": al, "mode": mode, "n_seed": n, "diff_mean": d.mean(),
                     "ci_low": d.mean() - half, "ci_high": d.mean() + half, "p": p,
                     "wins": int((d > 0).sum()), "local_mean": m.local_auprc.mean(),
                     "n_pairs": len(b), "n_gain_global_pos": int((b > 0).sum()),
                     "min_gain_global": b.min(), "median_gain_global": b.median()})
    out = pd.DataFrame(rows)
    # Holm qua các mức alpha trong cùng mode (2 mức ở E3)
    out["p_holm"] = out.groupby("mode").p.transform(lambda s: holm(s.to_numpy()) if s.notna().all() else np.nan)
    return out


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
    # mốc trên cùng: off cùng cấu hình nếu có (cùng rounds, lr với clip_only), không thì off E1
    top = "off_same_cfg" if (runs["mode"] == "off_same_cfg").any() else "off"
    seq = [top, "clip_only"] + [f"{e:g}" for e in EPS]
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
    c = pd.read_csv(res / f"{P}_clip.csv").merge(runs[["run_id", "alpha", "seed", "mode", "rounds"]],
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
    path = res / f"{P}_sens_runs.csv"
    if not path.exists():
        return None
    sens, _ = load(res, f"{P}_sens")
    c3 = sens.max_grad_norm.iloc[0]
    c1 = runs[runs.dp_mode == "dp"].max_grad_norm.iloc[0]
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
                    capsize=3, label=f"C = {c1:g} (chính), α = {al:g}")
        ax.errorbar(g.eps * 1.06, g.m3, yerr=g.s3, color=COLOR.get(al, INK), lw=1.5, ls="--",
                    marker="s", ms=4, capsize=3, mfc="white", label=f"C = {c3:g}, α = {al:g}")
    ax.set_xscale("log")
    ax.set_xticks(EPS[::-1])
    ax.set_xticklabels([f"{e:g}" for e in EPS[::-1]])
    style(ax)
    ax.set_xlabel(f"ε (δ = {DELTA})", color=INK)
    ax.set_ylabel("AUPRC test toàn cục", color=INK)
    ax.set_title("Phụ lục – độ nhạy theo C (không phải cấu hình chính)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(out_fig / f"{P}_sens_clip.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return t


def by_round_plot(res, runs, out_fig):
    """AUPRC test toàn cục theo vòng, mean qua seed, mỗi mode một đường; mỗi alpha một ô.
    Chỉ để xem đã hội tụ chưa; báo cáo vẫn dùng vòng cuối."""
    h = pd.read_csv(res / f"{P}_history.csv").merge(runs[["run_id", "alpha", "mode"]], on="run_id")
    modes = [m for m in ["off", "off_same_cfg", "clip_only"] + [f"{e:g}" for e in EPS] if m in set(h["mode"])]
    col = {"off": "#222222", "off_same_cfg": "#777777", "clip_only": MUTED} | {f"{e:g}": c for e, c in EPS_COLOR.items()}
    lab = {"off": "off (E1)", "off_same_cfg": "off (cùng cấu hình)", "clip_only": "clip-only"}
    fig, axes = plt.subplots(1, len(ALPHAS), figsize=(10, 3.6), sharey=True)
    for ax, al in zip(np.atleast_1d(axes), ALPHAS):
        g = h[h.alpha == al].groupby(["mode", "round"]).test_auprc.mean().reset_index()
        for m in modes:
            d = g[g["mode"] == m]
            ax.plot(d["round"], d.test_auprc, color=col[m], lw=1.6 if m[0].isdigit() else 1.1,
                    ls="-" if m[0].isdigit() else "--", label=lab.get(m, f"ε = {m}"))
        style(ax)
        ax.set_title(f"α = {al:g}", fontsize=10, color=INK)
        ax.set_xlabel("Vòng", color=INK)
    np.atleast_1d(axes)[0].set_ylabel("AUPRC test toàn cục (mean qua seed)", color=INK)
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(f"{P}: AUPRC theo vòng (chỉ để xem hội tụ; báo cáo dùng vòng cuối)", fontsize=10, color=INK)
    for ext in ("pdf", "png"):
        fig.savefig(out_fig / f"{P}_by_round.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def by_round_val(res, runs, out_fig) -> pd.DataFrame:
    """AUPRC VAL gộp theo vòng cho MỌI ô (alpha, mode): mỗi ô một khung, đường mảnh = từng seed (val),
    đường đậm = trung bình val, nét đứt xám = trung bình test (chỉ để đối chiếu hình dạng).
    Lý do: hình _by_round vẽ test; quyết định làm lại E3 (v1 -> v2) phải kiểm được trên val.
    Trả về bảng val/test trung bình qua seed tại các vòng R/5, 2R/5, ..., R."""
    h = pd.read_csv(res / f"{P}_history.csv").merge(runs[["run_id", "alpha", "mode", "rounds"]], on="run_id")
    modes = [m for m in ["off", "off_same_cfg", "clip_only"] + [f"{e:g}" for e in EPS] if m in set(h["mode"])]
    lab = {"off": "off (E1)", "off_same_cfg": "off (cùng cấu hình)", "clip_only": "clip-only"}
    fig, axes = plt.subplots(len(ALPHAS), len(modes), figsize=(2.1 * len(modes), 2.0 * len(ALPHAS)),
                             sharex=True, sharey=True, squeeze=False)
    rows = []
    for i, al in enumerate(ALPHAS):
        for j, m in enumerate(modes):
            ax, g = axes[i, j], h[(h.alpha == al) & (h["mode"] == m)]
            for _, gs in g.groupby("seed"):
                ax.plot(gs["round"], gs.val_auprc, color=COLOR[al], lw=0.5, alpha=0.4)
            mean = g.groupby("round")[["val_auprc", "test_auprc"]].mean()
            ax.plot(mean.index, mean.val_auprc, color=COLOR[al], lw=1.6)
            ax.plot(mean.index, mean.test_auprc, color=MUTED, lw=1, ls="--")
            style(ax)
            ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(lab.get(m, f"ε = {m}"), fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"α = {al:g}\nAUPRC val gộp", color=INK, fontsize=8)
            if len(mean):
                R = int(g.rounds.max())
                for r in [round(R * k / 5) for k in range(1, 6)]:
                    if r in mean.index:
                        rows.append({"alpha": al, "mode": m, "round": r, "n_seed": g.seed.nunique(),
                                     "val_auprc_mean": mean.val_auprc[r], "test_auprc_mean": mean.test_auprc[r]})
    for ax in axes[-1]:
        ax.set_xlabel("Vòng", color=INK, fontsize=8)
    axes[0, -1].plot([], [], color=MUTED, lw=1, ls="--", label="test (đối chiếu)")
    axes[0, -1].plot([], [], color=INK, lw=1.6, label="val, mean qua seed")
    axes[0, -1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(f"{P}: AUPRC VAL gộp theo vòng, mọi ô (đường mảnh = từng seed)", fontsize=10, color=INK)
    for ext in ("pdf", "png"):
        fig.savefig(out_fig / f"{P}_by_round_val.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


def plateau(res, runs, back=50, win=10, tol=0.01) -> pd.DataFrame:
    """Đã đi ngang chưa: AUPRC test ở vòng R−back so với vòng cuối R (mean qua seed), và trung bình
    trượt `win` vòng (R−back−win+1..R−back so với R−win+1..R) để bớt nhiễu từng vòng. Hiệu trượt > tol:
    'còn tăng'; < −tol: 'giảm'; còn lại 'đi ngang'. Chỉ mô tả, không dùng để chọn."""
    h = pd.read_csv(res / f"{P}_history.csv")
    h = h.drop(columns=[c for c in ("alpha", "seed", "mode", "rounds") if c in h]).merge(
        runs[["run_id", "alpha", "seed", "mode", "rounds"]], on="run_id")
    rows = []
    for (al, mode), g in h.groupby(["alpha", "mode"]):
        R = int(g.rounds.max())
        p = g.pivot_table(index="seed", columns="round", values="test_auprc")
        a, b = p[R - back], p[R]
        sa = p.loc[:, R - back - win + 1:R - back].mean(axis=1)
        sb = p.loc[:, R - win + 1:R].mean(axis=1)
        d = sb - sa
        rows.append({"alpha": al, "mode": mode, "round_a": R - back, "round_b": R,
                     "auprc_a": a.mean(), "auprc_b": b.mean(), "diff": (b - a).mean(),
                     "smooth_a": sa.mean(), "smooth_b": sb.mean(), "smooth_diff": d.mean(),
                     "smooth_diff_std": d.std(ddof=1), "seeds_up": int((d > 0).sum()), "n_seed": len(d),
                     "verdict": "còn tăng" if d.mean() > tol else "giảm" if d.mean() < -tol else "đi ngang"})
    order = {m: i for i, m in enumerate(["off", "off_same_cfg", "clip_only"] + [f"{e:g}" for e in EPS])}
    return pd.DataFrame(rows).sort_values(["alpha", "mode"], ascending=[False, True],
                                          key=lambda s: s.map(order) if s.name == "mode" else s)


def tuning_report(res, out_fig):
    """Tinh chỉnh nhiều seed: bảng val vòng cuối (mean ± std qua seed tinh chỉnh) và hình val theo vòng."""
    path = res / f"{P}_tuning.csv"
    if not path.exists() or "rounds" not in pd.read_csv(path, nrows=1):
        return None
    t = pd.read_csv(path)
    t = t[t.kind == "tune"]
    keys = ["rounds", "max_grad_norm", "lr", "batch_size"]
    rows = []
    for k, g in t.groupby(keys):
        rows.append(dict(zip(keys, k)) | {
            "val_auprc": ms(g.final_val_auprc), "val_mean": g.final_val_auprc.mean(),
            "test_auprc": ms(g.final_test_auprc), "n_seed": g.seed.nunique(),
            "n_collapsed": int(g.collapsed.astype(bool).sum()),
            "clip_frac_fraud_last": g.clip_frac_fraud_last.mean(), "selected": bool(g.selected.astype(bool).any())})
    ts = pd.DataFrame(rows).sort_values("val_mean", ascending=False)
    hp = res / f"{P}_tuning_history.csv"
    if hp.exists():
        h = pd.read_csv(hp).merge(t[["run_id", *keys]], on="run_id")
        lrs = sorted(t.lr.unique())
        fig, axes = plt.subplots(1, len(lrs), figsize=(3.4 * len(lrs), 3.2), sharey=True)
        for ax, lr in zip(np.atleast_1d(axes), lrs):
            for (r, C), g in h[h.lr == lr].groupby(["rounds", "max_grad_norm"]):
                m = g.groupby("round").val_auprc.mean()
                ax.plot(m.index, m.values, lw=1.4, ls="-" if C == min(t.max_grad_norm) else "--",
                        color="#257de0" if r == min(t.rounds) else "#e0712c", label=f"{r} vòng, C = {C:g}")
            style(ax)
            ax.set_title(f"lr = {lr:g}", fontsize=9, color=INK)
            ax.set_xlabel("Vòng", color=INK)
        np.atleast_1d(axes)[0].set_ylabel("AUPRC val gộp (mean qua seed tinh chỉnh)", color=INK)
        np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7, loc="lower right")
        fig.suptitle(f"{P}: tinh chỉnh, val theo vòng", fontsize=10, color=INK)
        for ext in ("pdf", "png"):
            fig.savefig(out_fig / f"{P}_tuning_by_round.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return ts


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", default=str(ROOT / "configs" / "e3.yaml"))
    a = ap.parse_args()
    res = ROOT / "results" / ("smoke" if a.smoke else "")
    fig_dir = ROOT / "figures" / ("smoke" if a.smoke else "")
    fig_dir.mkdir(parents=True, exist_ok=True)

    from fed import bank_data, prepare  # nạp dữ liệu chỉ để lấy tỉ lệ gian lận của test toàn cục
    from config import load_config
    global P, DELTA, E1, E1_RUNS, BASELINE_RUNS, LOCAL_DS
    cfg = load_config(a.config, a.smoke)
    E1 = (cfg["run"]["lr"], cfg["run"]["batch_size"], cfg["run"]["rounds"])
    P, DELTA = cfg["name"], f"{float(cfg['dp']['delta']):.0e}".replace("e-0", "e-")
    E1_RUNS = cfg.get("e1_runs", "e1_runs.csv")
    BASELINE_RUNS = cfg.get("baseline_runs", E1_RUNS)
    LOCAL_DS = cfg["run"].get("dataset", "ulb")

    ts = tuning_report(res, fig_dir)
    if ts is not None:
        ts.to_csv(res / f"{P}_tuning_summary.csv", index=False, encoding="utf-8-sig")
        with pd.option_context("display.width", 250):
            print("Tinh chỉnh: val vòng cuối, mean ± std qua seed tinh chỉnh\n" + ts.drop(columns=["val_mean"]).to_string(index=False))
    if not (res / f"{P}_runs.csv").exists():
        print(f"\nChưa có {P}_runs.csv: chỉ in phần tinh chỉnh.")
        return

    # run của config E3 (= run của e1.yaml với ULB; dataset sparkov với e3_sparkov.yaml)
    run = cfg["run"] | {"alpha": 1.0, "variant": "min20", "seed": 0}
    rate = float(bank_data(prepare(run)[0])[3][1].mean())

    runs, bank = load(res)
    runs["collapsed"] = runs.auprc <= 2 * rate
    runs[["run_id", "alpha", "seed", "mode", "auprc", "collapsed"]].sort_values(
        ["alpha", "mode", "seed"]).to_csv(res / f"{P}_collapse.csv", index=False)
    print(f"Tỉ lệ gian lận test toàn cục {rate:.5f}; ngưỡng sụp AUPRC <= {2 * rate:.5f}")
    print(f"Số lần sụp: {int(runs.collapsed.sum())}/{len(runs)}")

    sm = summary(runs)
    sm.to_csv(res / f"{P}_summary.csv", index=False, encoding="utf-8-sig")
    cols = ["alpha", "mode", "n_runs", "n_collapsed", "auprc", "worst_bank_auprc", "recall", "eps_actual_max"]
    for title, part in (("Phần 1", PART1 + ["off_same_cfg"]), ("Phần 2", PART2)):
        print(f"\n{title}\n" + sm[sm["mode"].isin(part)][cols].to_string(index=False))

    c = central()
    loc = local_mlp().groupby("alpha").local_auprc.mean()
    refs = [("MLP tập trung", c["mlp"], "#555555", "--"), ("XGBoost tập trung", c["xgboost"], "#222222", "-."),
            *[(f"MLP local 100 epoch, α = {al:g}", loc[al], COLOR[al], ":") for al in ALPHAS]]
    eps_plot(sm, "auprc", "AUPRC test toàn cục (vòng cuối)", f"{P}_eps_auprc",
             f"{P}: ε – AUPRC, min20, mean ± std qua 5 seed", refs, fig_dir)
    eps_plot(sm, "worst", "AUPRC của ngân hàng tệ nhất", f"{P}_eps_worst_bank",
             f"{P}: ngân hàng tệ nhất (test riêng), min20", [], fig_dir)
    sigma_plot(bank, runs, fig_dir)
    by_round_plot(res, runs, fig_dir)
    bv = by_round_val(res, runs, fig_dir)
    bv.to_csv(res / f"{P}_val_test_by_round.csv", index=False)

    # mốc chính (MLP local 100 epoch) ghi vào {P}_vs_local / {P}_bank_gain; các mốc khác thêm hậu tố
    for comp, suffix in COMPARATORS.items():
        if not has_comparator(comp):
            print(f"\nBỏ qua mốc {comp}: chưa có file kết quả")
            continue
        vl = vs_local(runs, comp)
        vl.to_csv(res / f"{P}_vs_local{suffix}.csv", index=False)
        bank_gain(runs, comp, bank).to_csv(res / f"{P}_bank_gain{suffix}.csv", index=False)
        name = lb.LABEL.get(comp, "XGBoost local")
        print(f"\nFedAvg+DP − {name} (cặp theo seed, CI 95% t)\n" + vl.round(4).to_string(index=False))
        print(f"ε nhỏ nhất mà FedAvg+DP vẫn hơn {name}\n" + smallest_eps(vl).to_string(index=False))

    pl = plateau(res, runs)
    pl.to_csv(res / f"{P}_plateau.csv", index=False, encoding="utf-8-sig")
    print("\nĐi ngang chưa: vòng R−50 so với vòng R (mean qua seed; trượt 10 vòng)\n" + pl.round(4).to_string(index=False))

    cs = clip_summary(res, runs)
    cs.to_csv(res / f"{P}_clip_summary.csv", index=False, encoding="utf-8-sig")
    print("\nTỉ lệ gradient bị cắt (C của cấu hình chính), gộp 5 ngân hàng\n"
          + cs.drop(columns=["fraud_mean", "legit_mean"]).to_string(index=False))

    st = sensitivity(res, runs, fig_dir)
    if st is not None:
        st.to_csv(res / f"{P}_sens_summary.csv", index=False, encoding="utf-8-sig")
        print("\nPhụ lục độ nhạy theo C\n" + st.drop(columns=["m1", "s1", "m3", "s3"]).to_string(index=False))

    mono = pd.concat([monotonic(runs), monotonic(runs, "worst_bank_auprc")], ignore_index=True)
    mono.to_csv(res / f"{P}_monotonic_check.csv", index=False)
    print("\nKiểm tra đơn điệu (AUPRC khi ε giảm)\n" + mono.round(4).to_string(index=False))
    bad = mono[mono.verdict != "ok"]
    if len(bad):
        print(f"\nCHÚ Ý: {len(bad)} chỗ AUPRC tăng khi ε giảm (xem bảng trên)")


if __name__ == "__main__":
    main()
