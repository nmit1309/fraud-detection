"""Tổng hợp thí nghiệm bổ sung (docs/EXT_PROTOCOL.md):  python src/report_ext.py

Ghi results/ext_fl_vs_local.csv (phần B; seeds = all10 là phân tích chính, new5 là lặp lại, old5 để đối chiếu)
và results/ext_canary_summary.csv (phần C); in thêm bảng chọn mu (phần A).
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

import local_baseline as lb
from data import ROOT
from report_fl_vs_local import holm

RES = ROOT / "results"
ALPHAS = (100.0, 1.0, 0.1)
OLD, NEW = list(range(5)), list(range(5, 10))
SETS = {"all10": OLD + NEW, "new5": NEW, "old5": OLD}


def tstat(d, mu0=0.0):
    """Trung bình, CI t 95 %, p hai phía so với mu0."""
    d = np.asarray(d, float)
    n = len(d)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return {"mean": d.mean(), "ci_low": d.mean() - h, "ci_high": d.mean() + h, "p": stats.ttest_1samp(d, mu0).pvalue}


def min20(name, setting, model="mlp"):
    r = pd.read_csv(RES / name)
    return r[(r.setting == setting) & (r.model == model) & (r.variant == "min20")]


def compare():
    from run_ext import pick_mu
    mu = pick_mu(pd.read_csv(RES / "ext_mu_tune.csv"))
    ext = pd.read_csv(RES / "ext_fedprox_runs.csv")
    fp = pd.concat([min20("e2_runs.csv", "fedprox"), ext], ignore_index=True)
    fp = fp[np.isclose(fp.mu, mu)].drop_duplicates("run_id")
    fl = {"fedavg": pd.concat([min20("e1_runs.csv", "fedavg"), min20("e1_ext_runs.csv", "fedavg")]), "fedprox": fp}
    loc = {"mlp_ep100": pd.concat([lb.runs("ulb", "ep100", "min20"), min20("e1_local_ep100_ext_runs.csv", "local")]),
           "xgboost": pd.concat([min20("e1_runs.csv", "local", "xgboost"), min20("e1_ext_runs.csv", "local", "xgboost")])}
    F = {k: v.set_index(["alpha", "seed"]).auprc.sort_index() for k, v in fl.items()}
    for k, s in F.items():
        assert s.index.is_unique and len(s) == 30, (k, len(s))
    for k, v in loc.items():
        assert not v.duplicated(["alpha", "seed", "bank"]).any() and len(v) == 150, (k, len(v))
    pairs = [(a, b) for a in F for b in loc] + [("fedprox", "fedavg")]
    rows = []
    for tag, seeds in SETS.items():
        for a, b in pairs:
            block = []
            for al in ALPHAS:
                x = F[a].loc[al].loc[seeds]
                if b in loc:
                    g = loc[b][np.isclose(loc[b].alpha, al) & loc[b].seed.isin(seeds)]
                    y = g.groupby("seed").auprc.mean().loc[seeds]
                    gain = int((x.loc[g.seed].to_numpy() > g.auprc.to_numpy()).sum())
                else:
                    y, gain = F[b].loc[al].loc[seeds], np.nan
                t = tstat(x.to_numpy() - y.to_numpy())
                block.append({"seeds": tag, "fl": a, "comparator": b, "mu": mu if a == "fedprox" else 0.0, "alpha": al,
                              "n_seed": len(seeds), "fl_mean": x.mean(), "fl_std": x.std(ddof=1), "comp_mean": y.mean(),
                              "comp_std": y.std(ddof=1), "diff": t["mean"], "ci_low": t["ci_low"], "ci_high": t["ci_high"],
                              "p": t["p"], "seeds_won": int((x.to_numpy() > y.to_numpy()).sum()), "n_gain_global_pos": gain,
                              "n_pairs": 5 * len(seeds) if b in loc else np.nan})
            for r, q in zip(block, holm([r["p"] for r in block])):
                rows.append(r | {"p_holm": q})
    return pd.DataFrame(rows)


def canary():
    c = pd.read_csv(RES / "ext_canary.csv")
    p = c[c.scope == "pooled"].pivot(index="seed", columns="mode", values="auc")
    assert len(p) == 5 and p.notna().all().all(), p
    rows, tests = [], []
    for m in ("off", "clip_only", "8", "2"):
        a = c[(c.scope == "pooled") & (c["mode"] == m)]
        t, r = tstat(p[m], 0.5), {}
        if m != "off":
            d = tstat(p[m] - p["off"])
            r = {"diff_off": d["mean"], "diff_ci_low": d["ci_low"], "diff_ci_high": d["ci_high"], "diff_p": d["p"]}
            tests.append(len(rows))
        rows.append({"mode": m, "local_epochs": int(a.local_epochs.iloc[0]), "n_member": int(a.n_member.iloc[0]),
                     "auc_mean": t["mean"], "auc_std": p[m].std(ddof=1), "auc_ci_low": t["ci_low"],
                     "auc_ci_high": t["ci_high"], "p_vs_half": t["p"], "tpr1_mean": a["tpr_at_fpr_0.01"].mean(),
                     "eps_max": a.eps_bound.max(), "eps_lb_max": a.eps_lb.max(),
                     "n_violation_all_scopes": int(c[c["mode"] == m].bound_violation.sum()),
                     "auprc_mean": a.auprc_global.mean(), **r})
    for i, q in zip(tests, holm([rows[i]["diff_p"] for i in tests])):
        rows[i]["diff_p_holm"] = q
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    t = pd.read_csv(RES / "ext_mu_tune.csv")
    print(t.pivot(index="mu", columns="seed", values="final_val_auprc").assign(mean=lambda d: d.mean(axis=1)).round(4))
    d = compare()
    d.to_csv(RES / "ext_fl_vs_local.csv", index=False)
    print(d[["seeds", "fl", "comparator", "alpha", "fl_mean", "comp_mean", "diff", "ci_low", "ci_high", "p", "p_holm",
             "seeds_won", "n_gain_global_pos", "n_pairs"]].round(4).to_string(index=False))
    if (RES / "ext_canary.csv").exists():
        c = canary()
        c.to_csv(RES / "ext_canary_summary.csv", index=False)
        print(c.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
