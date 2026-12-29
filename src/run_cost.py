"""Chi phí nghiệp vụ của FL và mô hình cục bộ (docs/EXT_PROTOCOL_2.md phần E). Không train.

    python src/run_cost.py --smoke
    python src/run_cost.py --jobs 4

Đọc checkpoint của E1, E3 và phần bổ sung, tính lại AUPRC và so với CSV gốc (lệch quá 1e-6 thì dừng), rồi
chọn ngưỡng theo chi phí trên val và chấm trên test toàn cục. Ghi results/cost_bank.csv:
  policy  own_val: ngân hàng tự chọn ngưỡng trên val của mình;  pooled_val: chỉ FL, ngưỡng chọn trên val gộp
"""
import argparse
import sys
from itertools import product

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from config import load_config
from costs import best_cost_threshold, cost_at
from data import LABEL, ROOT, dataset_of, features, load_splits, load_ulb
from fed import prepare
from models import MLP, predict_mlp
from run_ext import run_jobs

RES, CK = ROOT / "results", ROOT / "checkpoints"
COLUMNS = ["dataset", "alpha", "seed", "system", "bank_id", "policy", "alert_cost", "threshold", "cost", "savings",
           "n_alerts", "fraud_caught", "amount_caught", "amount_fraud", "n_test", "auprc", "run_id"]
# hệ thống cục bộ: {dataset: {tên: (model, [(CSV, thư mục checkpoint)])}}
LOCAL = {"ulb": {"mlp_local": ("mlp", ["e1_local_ep100", "e1_local_ep100_ext"]),
                 "xgb_local": ("xgboost", ["e1_ext_repro", "e1_ext"])},
         "sparkov": {"mlp_local": ("mlp", ["e1_sparkov_local_ep100"]), "xgb_local": ("xgboost", ["e1_sparkov"])}}


def amounts(cfg):
    if dataset_of(cfg)[0] == "ulb":
        return load_ulb()["Amount"]
    import sparkov
    # amt_log = log1p(amt)/10 ở float32: sai số tương đối cỡ 1e-6
    return np.expm1(sparkov.load_sparkov()["amt_log"].astype(float) * 10).round(2)


def fl_runs(ds, al, seed):
    """[(tên hệ thống, run_id, thư mục checkpoint, AUPRC gốc)]"""
    out = []
    if ds == "ulb":
        name = "e1_ext_repro" if seed < 5 else "e1_ext"
        r = pd.read_csv(RES / f"{name}_runs.csv")
        r = r[(r.setting == "fedavg") & np.isclose(r.alpha, al) & (r.seed == seed)]
        out.append(("fedavg", r.run_id.item(), name, r.auprc.item()))
    src = {"ulb": "e3_v2", "sparkov": "e3_sparkov"}[ds]
    g = pd.read_csv(RES / f"{src}_bank_gain.csv", dtype={"mode": str}).drop_duplicates("run_id")
    for r in g[np.isclose(g.alpha, al) & (g.seed == seed) & (g["mode"] != "off")].itertuples():
        name = {"off_same_cfg": "fedavg" if ds == "sparkov" else "fedavg_300", "clip_only": "clip_only"}.get(
            r.mode, f"eps{r.mode}")
        out.append((name, r.run_id, src, r.fl_auprc_global))
    return out


def job(run, ds, al, seed, variant, costs):
    cfg = prepare({**run, "alpha": float(al), "variant": variant, "seed": seed})[0]
    splits, test = load_splits(cfg)
    amt = amounts(cfg)
    xt, yt = features(test)
    at = amt.loc[test.index].to_numpy()
    val = {b: (*features(splits[b]["val"]), amt.loc[splits[b]["val"].index].to_numpy()) for b in sorted(splits)}
    yv_all, av_all = (np.concatenate([val[b][i] for b in val]) for i in (1, 2))
    total, rows = float(at[yt == 1].sum()), []

    def add(system, run_id, b, pv, pt, y, a, policy, auprc):
        for c in costs:
            t = best_cost_threshold(y, a, pv, c)
            k, hit = cost_at(yt, at, pt, t, c), (pt >= t) & (yt == 1)
            rows.append({"dataset": ds, "alpha": float(al), "seed": seed, "system": system, "bank_id": b,
                         "policy": policy, "alert_cost": c, "threshold": t, "cost": k, "savings": 1 - k / total,
                         "n_alerts": int((pt >= t).sum()), "fraud_caught": int(hit.sum()),
                         "amount_caught": float(at[hit].sum()), "amount_fraud": total, "n_test": len(yt),
                         "auprc": auprc, "run_id": run_id})

    def check(pt, want, run_id):
        ap = average_precision_score(yt, pt)
        if abs(ap - want) > 1e-6:
            raise RuntimeError(f"{run_id}: AUPRC tính lại {ap} khác CSV {want}")
        return ap

    def mlp(path):
        m = MLP(xt.shape[1])
        m.load_state_dict(torch.load(path, weights_only=False)["state_dict"])
        return lambda x: predict_mlp(m, x)

    fl = [(s, rid, mlp(CK / d / f"{rid}.pt"), want) for s, rid, d, want in fl_runs(ds, al, seed)]
    fl = [(s, rid, {b: f(val[b][0]) for b in val}, f(xt), want) for s, rid, f, want in fl]
    fx = pd.read_csv(RES / "ext2_fedxgb.csv")
    r = fx[(fx.dataset == ds) & np.isclose(fx.alpha, al) & (fx.seed == seed)]
    z = np.load(CK / "ext2" / f"{r.run_id.item()}.npz")
    fl.append(("fedxgb", r.run_id.item(), {b: z[f"val{b}"] for b in val}, z["test"], r.auprc.item()))
    for s, rid, pv, pt, want in fl:
        ap = check(pt, want, rid)
        for b in val:
            add(s, rid, b, pv[b], pt, val[b][1], val[b][2], "own_val", ap)
        for b in val:
            add(s, rid, b, np.concatenate([pv[i] for i in val]), pt, yv_all, av_all, "pooled_val", ap)

    for system, (model, names) in LOCAL[ds].items():
        for name in names:
            r = pd.read_csv(RES / f"{name}_runs.csv")
            r = r[(r.setting == "local") & (r.model == model) & (r.variant == variant) & np.isclose(r.alpha, al)
                  & (r.seed == seed)]
            for q in r.itertuples():
                b = int(q.bank)
                if model == "mlp":
                    f = mlp(CK / name / f"{q.run_id}.pt")
                else:
                    m = joblib.load(CK / name / f"{q.run_id}.joblib")["model"]
                    f = lambda x, m=m: m.predict_proba(x)[:, 1]
                pt = f(xt)
                add(system, q.run_id, b, f(val[b][0]), pt, val[b][1], val[b][2], "own_val", check(pt, q.auprc, q.run_id))
    d = pd.DataFrame(rows)
    n = d[d.policy == "own_val"].groupby(["system", "alert_cost"]).bank_id.nunique()
    if not (n == len(val)).all() or not {"mlp_local", "xgb_local", "fedavg", "fedxgb"} <= set(d.system):
        raise RuntimeError(f"Thiếu hệ thống hoặc ngân hàng: {n[n != len(val)]}")
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "cost.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config(a.config, a.smoke)
    out = RES / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    costs, rows = [float(c) for c in cfg["alert_costs"]], []
    jobs = [(f"{ds} alpha={al:g} seed={s}", job,
             (load_config(ROOT / "configs" / d["base"])["run"], ds, al, s, cfg["variant"], costs))
            for ds, d in cfg["datasets"].items() for al, s in product(d["alphas"], d["seeds"])]
    run_jobs(jobs, a.jobs, rows.extend)
    d = pd.DataFrame(rows)[COLUMNS].sort_values(["dataset", "alpha", "seed", "system", "policy", "alert_cost", "bank_id"],
                                                ascending=[False, False, True, True, True, True, True])
    d.to_csv(out / "cost_bank.csv", index=False)
    print(f"Ghi {out / 'cost_bank.csv'}: {len(d)} dòng")


if __name__ == "__main__":
    main()
