"""Tổng hợp đợt 4 (docs/EXT_PROTOCOL_4.md):  python src/report_ext3.py

Ghi results/ext3_dp_compare.csv (phần I) và results/ext3_dp_lira_summary.csv (phần J, nếu đã chạy LiRA).
"""
import sys

import numpy as np
import pandas as pd

import local_baseline as lb
from config import load_config
from data import ROOT
from report_ext import min20, tstat
from report_fl_vs_local import holm
from run_ext3 import pick

RES = ROOT / "results"
# (mốc, hạt giống, vai trò); mỗi dòng là một họ Holm qua 6 ô (alpha, epsilon)
TESTS = [("v2", range(5), "chính 1"), ("mlp_ep100", range(10), "chính 2"), ("xgboost", range(10), "phụ"),
         ("mlp_ep100", range(5, 10), "phụ")]


def compare():
    p = load_config(ROOT / "configs" / "ext3.yaml")["parts"]
    best = pick(pd.read_csv(RES / "ext3_dp_tune.csv"), p["tune"])[0]
    r = pd.read_csv(RES / "ext3_dp_runs.csv")
    m = p["main"]
    assert len(r) == len(m["epsilons"]) * len(m["alphas"]) * len(m["seeds"]) and not r.run_id.duplicated().any()
    assert (r.optimizer == best[0]).all() and np.isclose(r.lr, best[1]).all() and (r.eps_actual_max <= r.target_epsilon).all()
    r = r.assign(auprc=r[f"test_{best[2]}"])
    v2 = pd.read_csv(RES / "e3_v2_runs.csv")
    v2 = v2[v2.dp == True]  # noqa: E712
    local = {"mlp_ep100": pd.concat([lb.runs("ulb", "ep100", "min20"), min20("e1_local_ep100_ext_runs.csv", "local")]),
             "xgboost": pd.concat([min20("e1_runs.csv", "local", "xgboost"), min20("e1_ext_runs.csv", "local", "xgboost")])}
    rows = []
    for name, seeds, role in TESTS:
        seeds, block = list(seeds), []
        for al in m["alphas"]:
            for e in m["epsilons"]:
                g = r[np.isclose(r.alpha, al) & (r.target_epsilon == e)].set_index("seed")
                x, won = g.auprc.loc[seeds], np.nan
                if name == "v2":
                    y = v2[np.isclose(v2.alpha, al) & (v2.target_epsilon == e)].set_index("seed").auprc.loc[seeds]
                else:
                    b = local[name]
                    b = b[np.isclose(b.alpha, al) & b.seed.isin(seeds)]
                    assert len(b) == 5 * len(seeds)
                    y, won = b.groupby("seed").auprc.mean().loc[seeds], int((x.loc[b.seed].to_numpy() > b.auprc.to_numpy()).sum())
                d = x.to_numpy() - y.to_numpy()
                t = tstat(d)
                block.append({"comparator": name, "role": role, "seeds": f"{seeds[0]}-{seeds[-1]}", "alpha": al, "epsilon": e,
                              "n_seed": len(seeds), "v3_mean": x.mean(), "v3_std": x.std(ddof=1), "comp_mean": y.mean(),
                              "comp_std": y.std(ddof=1), "diff": t["mean"], "ci_low": t["ci_low"], "ci_high": t["ci_high"],
                              "p": t["p"], "seeds_won": int((d > 0).sum()), "pairs_won": won,
                              "collapsed": int((x <= 2 * g.base_rate_test.loc[seeds]).sum())})
        rows += [q | {"p_holm": h} for q, h in zip(block, holm([q["p"] for q in block]))]
    return pd.DataFrame(rows)


def lira():
    """Ghép cặp theo cách chia: AUC v3 (ε = 8) trừ AUC không DP. Kiểm định chính: nhóm gian lận, lira và server_lira."""
    key = ["group", "attack", "seed"]
    n = pd.read_csv(RES / "ext3_dp_lira.csv").groupby(key).auc.agg(["mean", "size"])
    o = pd.read_csv(RES / "ext2_lira.csv")
    o = o[o["mode"].astype(str) == "off"].groupby(key).auc.agg(["mean", "size"])
    assert (n["size"] == 32).all() and (o["size"] == 32).all() and n.index.equals(o.index)
    rows = []
    for g in ("fraud", "legit"):
        for at in n.loc[g].index.get_level_values(0).unique():
            a, b = n.loc[(g, at), "mean"], o.loc[(g, at), "mean"]
            assert list(a.index) == list(b.index) == list(range(5))
            h, d = tstat(a, .5), tstat(a - b)
            rows.append({"group": g, "attack": at, "n_partition": 5, "auc_dp": h["mean"], "auc_dp_ci_low": h["ci_low"],
                         "auc_dp_ci_high": h["ci_high"], "auc_dp_p": h["p"], "auc_off": b.mean(), "diff": d["mean"],
                         "diff_ci_low": d["ci_low"], "diff_ci_high": d["ci_high"], "diff_p": d["p"]})
    t = pd.DataFrame(rows)
    main = (t.group == "fraud") & t.attack.isin(["lira", "server_lira"])
    t["main_test"] = main
    t.loc[main, "diff_p_holm"] = holm(list(t[main].diff_p))
    return t


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t = compare()
    t.to_csv(RES / "ext3_dp_compare.csv", index=False)
    print(t.drop(columns=["n_seed"]).round(4).to_string(index=False))
    if (RES / "ext3_dp_lira.csv").exists():
        t = lira()
        t.to_csv(RES / "ext3_dp_lira_summary.csv", index=False)
        print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
