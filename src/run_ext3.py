"""Đợt 4: cải thiện độ chính xác khi có DP (docs/EXT_PROTOCOL_4.md, configs/ext3.yaml).

    python src/run_ext3.py --smoke --jobs 4
    python src/run_ext3.py --jobs 8 --parts tune

  tune  chọn (optimizer, lr, vòng cuối | trung bình) theo val gộp; điểm dừng 1   -> ext3_dp_tune.csv
  main  v3 trên hạt giống 0–9                                                    -> ext3_dp_runs.csv
  lira  LiRA với v3, ε = 8, nhiều cách chia; điểm dừng 2                         -> ext3_dp_lira.csv
Lần chạy đã có thì bỏ qua. Không động tới file của E1–E6 và các đợt trước.
"""
import argparse
import sys
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from config import load_config
from data import ROOT, describe_test
from dp_avg import Averager
from fed import bank_data, prepare, run_federated
from models import MLP, predict_mlp
from records import upsert
from run_ext import done_ids, run_jobs
from run_ext2 import LIRA_COLUMNS, job_lira, lira_metrics, lira_path

PARTS = ("tune", "main", "lira")
COLUMNS = ["run_id", "alpha", "variant", "seed", "target_epsilon", "eps_actual_max", "delta", "optimizer", "lr",
           "sample_rate", "rounds", "avg_last", "max_grad_norm", "val_last", "val_avg", "test_last", "test_avg",
           "base_rate_val", "base_rate_test"]


def dp_cfg(run, d, alpha, variant, seed, eps, opt, lr):
    return {**run, "alpha": float(alpha), "variant": variant, "seed": seed, "rounds": d["rounds"], "optimizer": opt,
            "lr": float(lr), "dp": True, "dp_mode": "dp", "target_epsilon": float(eps), "delta": float(d["delta"]),
            "max_grad_norm": float(d["max_grad_norm"]), "sample_rate": float(d["sample_rate"])}


def job(cfg, k):
    """Một lần train, chấm cả mô hình vòng cuối lẫn trung bình K vòng cuối."""
    torch.set_num_threads(1)
    avg = Averager(cfg["rounds"], k)
    r = run_federated(cfg, update_hook=avg)
    _, (xv, yv), _, (xt, yt) = bank_data(r["config"])
    model = MLP(xv.shape[1])
    model.load_state_dict(avg.average(r["state"]))
    ap = lambda x, y: float(average_precision_score(y, predict_mlp(model, x)))
    row, c = r["row"], r["config"]
    return {q: row[q] for q in ("run_id", "alpha", "variant", "seed", "target_epsilon", "eps_actual_max", "delta",
                                "optimizer", "lr", "rounds", "max_grad_norm")} | {
        "sample_rate": c["sample_rate"], "avg_last": k, "val_last": r["history"][-1]["val_auprc"], "val_avg": ap(xv, yv),
        "test_last": row["auprc"], "test_avg": ap(xt, yt), "base_rate_val": float(yv.mean()),
        "base_rate_test": float(yt.mean())}


def pick(t, p):
    """(optimizer, lr, "last" | "avg"), val trung bình, có hạt giống sụp không. Hoà: theo thứ tự trong config."""
    best = None
    for (opt, lr), kind in product(p["optimizers"], ("last", "avg")):
        g = t[(t.optimizer == opt) & np.isclose(t.lr, float(lr)) & t.seed.isin(p["seeds"])]
        if sorted(g.seed) != sorted(p["seeds"]):
            raise SystemExit(f"thiếu lần chạy tinh chỉnh {opt} {lr}: chạy --parts tune trước")
        v = g[f"val_{kind}"]
        if best is None or v.mean() > best[1]:
            best = ((opt, float(lr), kind), float(v.mean()), bool((v <= 2 * g.base_rate_val).any()))
    return best


def gate1(out, p, force=False):
    (opt, lr, kind), val, collapsed = pick(pd.read_csv(out / "ext3_dp_tune.csv"), p)
    ok = force or (val >= p["min_val"] and not collapsed)  # force: chỉ cho --smoke, mô hình vài vòng luôn sụp
    print(f"Chọn {opt} lr={lr:g} ({kind}): val {val:.4f}, cần {p['min_val']}, sụp: {collapsed} -> "
          f"{'ĐẠT' if ok else 'DỪNG'} điểm dừng 1", flush=True)
    return (opt, lr, kind) if ok else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "ext3.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    a = ap.parse_args()
    cfg = load_config(a.config, a.smoke)
    run, d, parts = cfg["run"], cfg["dp"], cfg["parts"]
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    ckpt = ROOT / "checkpoints" / ("smoke" if a.smoke else "") / "ext3"
    out.mkdir(parents=True, exist_ok=True)
    print(describe_test(run), flush=True)

    def train(path, cfgs):
        have = done_ids(path)
        jobs = [(f"{c['optimizer']} lr={c['lr']:g} eps={c['target_epsilon']:g} a={c['alpha']:g} seed={c['seed']}",
                 job, (c, d["avg_last"])) for c in cfgs if prepare(c)[2] not in have]
        run_jobs(jobs, a.jobs, lambda r: upsert(path, [r], COLUMNS))

    for part in a.parts:
        print(f"\n=== {part} ===", flush=True)
        p = parts[part]
        if part == "tune":
            train(out / "ext3_dp_tune.csv", [dp_cfg(run, d, p["alpha"], p["variant"], s, p["epsilon"], o, lr)
                                             for (o, lr), s in product(p["optimizers"], p["seeds"])])
            t = pd.read_csv(out / "ext3_dp_tune.csv")  # chỉ in val: chọn không nhìn test
            print(t.groupby(["optimizer", "lr"])[["val_last", "val_avg"]].agg(["mean", "std"]).round(4).to_string())
            gate1(out, p, a.smoke)
            continue
        best = gate1(out, parts["tune"], a.smoke)
        if best is None:
            return
        opt, lr, kind = best
        if part == "main":
            train(out / "ext3_dp_runs.csv", [dp_cfg(run, d, al, p["variant"], s, e, opt, lr)
                                             for e, al, s in product(p["epsilons"], p["alphas"], p["seeds"])])
            t = pd.read_csv(out / "ext3_dp_runs.csv")
            print(t.groupby(["alpha", "target_epsilon"])[f"test_{kind}"].agg(["mean", "std", "count"]).round(4).to_string())
            continue
        t = pd.read_csv(out / "ext3_dp_runs.csv")
        new = t[np.isclose(t.alpha, float(p["alpha"])) & (t.target_epsilon == p["mode"]) & t.seed.isin(p["seeds"])]
        v2 = pd.read_csv(ROOT / "results" / "e3_v2_runs.csv")
        v2 = v2[np.isclose(v2.alpha, float(p["alpha"])) & (v2.target_epsilon == p["mode"]) & (v2.dp == True)  # noqa: E712
                & v2.seed.isin(p["seeds"])]
        assert len(new) == len(v2) == len(p["seeds"])
        drop = v2.auprc.mean() - new[f"test_{kind}"].mean()
        print(f"v2 − v3 ở ε = {p['mode']}: {drop:+.4f}, cho phép {p['max_drop']}", flush=True)
        if drop > p["max_drop"]:
            print("DỪNG ở điểm dừng 2", flush=True)
            return
        q = p | {"rounds": d["rounds"], "max_grad_norm": d["max_grad_norm"], "delta": d["delta"],
                 "extra": {"optimizer": opt, "lr": lr, "sample_rate": float(d["sample_rate"])}}
        jobs = [(f"lira v3 seed={s} m={k}", job_lira,
                 (run, q, s, k, lira_path(ckpt, q, s, k), Averager(d["rounds"], d["avg_last"]) if kind == "avg" else None))
                for s, k in product(p["seeds"], range(p["n_models"])) if not lira_path(ckpt, q, s, k).exists()]
        run_jobs(jobs, a.jobs, lambda _: None)
        for s in p["seeds"]:
            upsert(out / "ext3_dp_lira.csv", lira_metrics(ckpt, q, s), LIRA_COLUMNS)


if __name__ == "__main__":
    main()
