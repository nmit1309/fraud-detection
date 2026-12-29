"""Tổng hợp phần D–G (docs/EXT_PROTOCOL_2.md):  python src/report_ext2.py [--parts lira fedxgb sparkov e4 cost]

Ghi results/ext2_lira_summary.csv, ext2_fedxgb_compare.csv, ext2_sparkov_compare.csv, e4_sparkov_mia_summary.csv,
cost_compare.csv, cost_breakeven.csv. Hiệu cặp theo hạt giống, CI t 95 %, Holm qua các mức alpha của mỗi so sánh.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import local_baseline as lb
from data import ROOT
from report_ext import min20, tstat
from report_fl_vs_local import holm

RES = ROOT / "results"
ALPHAS = (100.0, 1.0, 0.1)


def paired(a, b, seeds, **info):
    """a, b: Series theo (alpha, seed). Một dòng mỗi alpha có đủ số liệu, kèm p Holm."""
    rows = []
    for al in ALPHAS:
        if al not in a.index.get_level_values(0) or al not in b.index.get_level_values(0):
            continue
        x, y = a.loc[al].loc[seeds].to_numpy(), b.loc[al].loc[seeds].to_numpy()
        t = tstat(x - y)
        rows.append({**info, "alpha": al, "n_seed": len(seeds), "a_mean": x.mean(), "a_std": x.std(ddof=1),
                     "b_mean": y.mean(), "b_std": y.std(ddof=1), "diff": t["mean"], "ci_low": t["ci_low"],
                     "ci_high": t["ci_high"], "p": t["p"], "seeds_won": int((x > y).sum())})
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = q
    return rows


def by_seed(d, value="auprc"):
    s = d.groupby(["alpha", "seed"])[value]
    return s.mean().sort_index()


def local_seed(ds):
    """AUPRC mốc cục bộ, trung bình 5 ngân hàng: {tên: Series}"""
    if ds == "ulb":
        d = {"mlp_local": pd.concat([lb.runs("ulb", "ep100", "min20"), min20("e1_local_ep100_ext_runs.csv", "local")]),
             "xgb_local": pd.concat([min20("e1_runs.csv", "local", "xgboost"), min20("e1_ext_runs.csv", "local", "xgboost")])}
        n = 10
    else:
        d = {"mlp_local": lb.runs("sparkov", "ep100", "min20"), "xgb_local": min20("e1_sparkov_runs.csv", "local", "xgboost")}
        n = 5
    for k, v in d.items():
        assert not v.duplicated(["alpha", "seed", "bank"]).any() and len(v) == 15 * n, (ds, k, len(v))
    return {k: by_seed(v) for k, v in d.items()}


def fedavg_seed(ds):
    if ds == "ulb":
        return by_seed(pd.concat([min20("e1_runs.csv", "fedavg"), min20("e1_ext_runs.csv", "fedavg")]))
    g = pd.read_csv(RES / "e3_sparkov_bank_gain.csv", dtype={"mode": str})
    g = g[g["mode"] == "off_same_cfg"].drop_duplicates("run_id")
    assert len(g) == 15
    return by_seed(g, "fl_auprc_global")


def lira():
    d = pd.read_csv(RES / "ext2_lira.csv", dtype={"mode": str})
    vals = ["auc", "tpr_at_fpr_0.01", "tpr_at_fpr_0.001"]
    m = d.groupby(["mode", "group", "attack", "seed"])[vals].mean()
    rows = []
    for (mode, g, atk), x in m.groupby(level=[0, 1, 2]):
        x = x.droplevel([0, 1, 2])
        r = {"mode": mode, "group": g, "attack": atk, "n_partition": len(x), **{f"{v}_mean": x[v].mean() for v in vals}}
        if len(x) > 1:
            for v, h in zip(vals, (0.5, 0.01, 0.001)):
                if x[v].notna().all():
                    t = tstat(x[v], h)
                    r |= {f"{v}_ci_low": t["ci_low"], f"{v}_ci_high": t["ci_high"], f"{v}_p": t["p"]}
            if atk != "loss":
                t = tstat(x.auc - m.loc[(mode, g, "loss")].auc)
                r |= {"auc_minus_loss": t["mean"], "auc_minus_loss_ci_low": t["ci_low"], "auc_minus_loss_ci_high": t["ci_high"]}
        rows.append(r)
    t = pd.DataFrame(rows)
    for atk in t.attack.unique():  # kiểm định chính: lira (phần D), server_lira (phần H); Holm qua hai nhóm
        pick = t.index[(t["mode"] == "off") & (t.attack == atk)]
        t.loc[pick, "auc_p_holm"] = holm(t.loc[pick, "auc_p"])
    t.to_csv(RES / "ext2_lira_summary.csv", index=False)
    return t


def canary():
    """Phần H: ba mức kẻ tấn công trên canary."""
    d = pd.read_csv(RES / "ext_canary_attacks.csv", dtype={"mode": str})
    rows = []
    for atk in ("final", "participant", "server"):
        c = d[d.attack == atk]
        p = c[c.scope == "pooled"].pivot(index="seed", columns="mode", values="auc")
        assert len(p) == 5 and p.notna().all().all()
        part = []
        for m in ("off", "clip_only", "8", "2"):
            a, t = c[(c.scope == "pooled") & (c["mode"] == m)], tstat(p[m], 0.5)
            r = {"attack": atk, "mode": m, "auc_mean": t["mean"], "auc_ci_low": t["ci_low"], "auc_ci_high": t["ci_high"],
                 "p_vs_half": t["p"], "tpr1_mean": a["tpr_at_fpr_0.01"].mean(), "eps_max": a.eps_bound.max(),
                 "eps_lb_max": a.eps_lb.max(), "n_violation_all_scopes": int(c[c["mode"] == m].bound_violation.sum())}
            if m != "off":
                t = tstat(p[m] - p["off"])
                r |= {"diff_off": t["mean"], "diff_ci_low": t["ci_low"], "diff_ci_high": t["ci_high"], "diff_p": t["p"]}
            part.append(r)
        for r, q in zip(part[1:], holm([r["diff_p"] for r in part[1:]])):
            r["diff_p_holm"] = q
        rows += part
    t = pd.DataFrame(rows)
    t.to_csv(RES / "ext_canary_attacks_summary.csv", index=False)
    return t


def fedxgb():
    d, rows = pd.read_csv(RES / "ext2_fedxgb.csv"), []
    for ds, n in (("ulb", 10), ("sparkov", 5)):
        x = d[d.dataset == ds]
        assert len(x) == 3 * n
        c = (pd.concat([min20("e1_runs.csv", "central", "xgboost"), min20("e1_central_ext_runs.csv", "central", "xgboost")])
             if ds == "ulb" else min20("e1_sparkov_runs.csv", "central", "xgboost"))
        comps = {**local_seed(ds), "fedavg": fedavg_seed(ds), "xgb_pooled": by_seed(c)}
        for col in ("auprc", "auprc_last"):
            for k, s in comps.items():
                rows += paired(by_seed(x, col), s, list(range(n)), dataset=ds, fl="fedxgb" if col == "auprc" else "fedxgb_600",
                               comparator=k)
    t = pd.DataFrame(rows)
    t.to_csv(RES / "ext2_fedxgb_compare.csv", index=False)
    return t


def sparkov():
    d = pd.read_csv(RES / "ext2_sparkov_runs.csv")
    comps, rows = {**local_seed("sparkov"), "fedavg": fedavg_seed("sparkov")}, []
    for s, n in (("fedprox", 15), ("fedavg_uniform", 5)):
        x = d[d.setting == s]
        assert len(x) == n
        for k, c in comps.items():
            rows += paired(by_seed(x), c, list(range(5)), fl=s, comparator=k)
    t = pd.DataFrame(rows)
    t.to_csv(RES / "ext2_sparkov_compare.csv", index=False)
    return t


def e4():
    d = pd.read_csv(RES / "e4_sparkov_mia.csv", dtype={"mode": str})
    rows = []
    for (al, m, g, a), x in d[d.scope == "pooled"].groupby(["alpha", "mode", "group", "attack"]):
        t = tstat(x.auc, 0.5)
        rows.append({"alpha": al, "mode": m, "group": g, "attack": a, "n_seed": len(x), "auc_mean": t["mean"],
                     "auc_ci_low": t["ci_low"], "auc_ci_high": t["ci_high"], "p": t["p"],
                     "tpr1_mean": x["tpr_at_fpr_0.01"].mean()})
    t = pd.DataFrame(rows)
    t["p_holm_all"] = holm(t.p)
    t["n_violation_all_rows"] = int(d.bound_violation.sum())
    t.to_csv(RES / "e4_sparkov_mia_summary.csv", index=False)
    return t


def cost():
    d = pd.read_csv(RES / "cost_bank.csv")
    rows, be = [], []
    for ds, n in (("ulb", 10), ("sparkov", 5)):
        for c in sorted(d.alert_cost.unique()):
            z = d[(d.dataset == ds) & (d.alert_cost == c)]
            for pol in ("own_val", "pooled_val"):
                for f in ("fedavg", "fedxgb"):
                    for k in ("mlp_local", "xgb_local"):
                        a = by_seed(z[(z.system == f) & (z.policy == pol)], "savings")
                        b = by_seed(z[(z.system == k) & (z.policy == "own_val")], "savings")
                        rows += paired(a, b, list(range(n)), dataset=ds, alert_cost=c, fl_policy=pol, fl=f, comparator=k)
            # hòa vốn: tiền tiết kiệm thêm nhờ FL trên 10 000 giao dịch, từng cặp (ngân hàng, hạt giống) 0–4
            key = ["alpha", "seed", "bank_id"]
            own = z[(z.policy == "own_val") & (z.seed < 5)]
            for k in ("mlp_local", "xgb_local"):
                loc = own[own.system == k].set_index(key).cost
                for (f, al), g in own[~own.system.isin(["mlp_local", "xgb_local"])].groupby(["system", "alpha"]):
                    g = g.set_index(key)
                    v = (loc.loc[g.index] - g.cost) / g.n_test * 1e4
                    s = v.groupby("seed").mean()
                    t = tstat(s)
                    be.append({"dataset": ds, "alert_cost": c, "comparator": k, "system": f, "alpha": al,
                               "n_pairs": len(v), "n_positive": int((v > 0).sum()), "breakeven_mean": t["mean"],
                               "ci_low": t["ci_low"], "ci_high": t["ci_high"], "breakeven_median_pair": v.median()})
    t, b = pd.DataFrame(rows), pd.DataFrame(be)
    t.to_csv(RES / "cost_compare.csv", index=False)
    b.to_csv(RES / "cost_breakeven.csv", index=False)
    main = t[(t.alert_cost == 2.5) & (t.fl_policy == "own_val")]
    return pd.concat([main, b[(b.alert_cost == 2.5)]], keys=["so sánh", "hòa vốn"])


PARTS = {"lira": lira, "canary": canary, "fedxgb": fedxgb, "sparkov": sparkov, "e4": e4, "cost": cost}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400)
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    for p in ap.parse_args().parts:
        print(f"\n=== {p} ===")
        print(PARTS[p]().round(4).to_string(index=False))


if __name__ == "__main__":
    main()
