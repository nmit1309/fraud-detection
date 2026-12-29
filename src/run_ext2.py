"""Thí nghiệm bổ sung phần D, F, G (docs/EXT_PROTOCOL_2.md, configs/ext2.yaml).

    python src/run_ext2.py --smoke --jobs 4
    python src/run_ext2.py --jobs 8 --parts lira

  lira, lira_dp            shadow model; margin từng mô hình -> checkpoints/ext2/, chỉ số -> ext2_lira.csv
  fedxgb, fedxgb_sparkov   XGBoost liên kết -> ext2_fedxgb.csv, điểm dự đoán -> checkpoints/ext2/
  sparkov_mu, sparkov_fl   chọn mu, rồi FedProx và tổng hợp đều trên Sparkov
                           -> ext2_sparkov_mu.csv, ext2_sparkov_runs.csv, ext2_sparkov_per_bank.csv
Lần chạy đã có kết quả thì bỏ qua. Không động tới file của E1–E6.
"""
import argparse
import sys
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import lira
import mia
from config import load_config
from data import ROOT, describe_test, load_splits, pool
from data import prepare as features_of
from fed import bank_data, prepare, run_federated
from fl_attack import LEVELS, Observer
from records import BANK_COLUMNS, RUN_COLUMNS, upsert
from run_ext import MU_COLUMNS, canary_cfg, done_ids, job_fl, pick_mu, run_jobs

PARTS = ("lira", "lira_dp", "fedxgb", "fedxgb_sparkov", "sparkov_mu", "sparkov_fl")
LIRA_COLUMNS = ["run_id", "mode", "alpha", "variant", "seed", "model", "rounds", "n_models", "group", "attack",
                "n_member", "n_nonmember", "auc", *[mia.tpr_name(t) for t in mia.FPR_TARGETS], "auprc_global"]
XGB_COLUMNS = ["run_id", "dataset", "alpha", "variant", "seed", "auprc", "auprc_last", "val_auprc", "best_round",
               "stop_round", "rounds", "n_fraud_train"]


N_LEGIT = 6_000  # phần H: số giao dịch hợp lệ mỗi ngân hàng để chấm participant và server


def lira_path(ckpt, p, seed, k):
    return ckpt / f"lira_{p['mode']}_a{float(p['alpha']):g}_s{seed}_r{p['rounds']}_n{p['n_models']}_m{k}.npz"


def candidates(y, seed, bank):
    legit = np.flatnonzero(y == 0)
    pick = np.random.default_rng([lira.SEED_OFFSET + 1, seed, bank]).choice(legit, min(N_LEGIT, len(legit)), replace=False)
    return np.sort(np.r_[np.flatnonzero(y == 1), pick])


def job_lira(run, p, seed, k, path, hook=None):
    """Mô hình thứ k: phân hoạch của hạt giống `seed`, train trên các mẫu có mặt nạ bật.
    hook (dp_avg.Averager): mô hình cuối là trung bình các vòng cuối (phần J)."""
    part = {**run, "alpha": float(p["alpha"]), "variant": p["variant"], "seed": seed}
    base = bank_data(prepare(part)[0])[0]
    mask = {b: lira.masks(len(y), p["n_models"], seed, b)[k] for b, (_, y) in base.items()}
    # hạt giống riêng cho khởi tạo và thứ tự batch; tập train lấy từ `base` nên phân hoạch không đổi
    cfg = canary_cfg(run, p, p["mode"], 100_000 + 1_000 * seed + k, 1) | p.get("extra", {})
    cand = {b: candidates(y, seed, b) for b, (_, y) in base.items()}
    obs = Observer({b: (x[cand[b]], y[cand[b]]) for b, (x, y) in base.items()})
    res = run_federated(cfg, train_hook=lambda _: {b: (x[mask[b]], y[mask[b]]) for b, (x, y) in base.items()},
                        update_hook=obs if hook is None else lambda *a: (obs(*a), hook(*a)))
    final = res["state"] if hook is None else hook.average(res["state"])
    sc = obs.scores(final)
    model = mia.load_model(final, next(iter(base.values()))[0].shape[1])
    banks = sorted(base)
    m = np.concatenate([mia.per_sample_margin(model, *base[b]) for b in banks])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, margin=m, member=np.concatenate([mask[b] for b in banks]),
             y=np.concatenate([base[b][1] for b in banks]), auprc=res["row"]["auprc"],
             cand_member=np.concatenate([mask[b][cand[b]] for b in banks]),
             cand_y=np.concatenate([base[b][1][cand[b]] for b in banks]),
             **{k: np.concatenate([sc[k][b] for b in banks]) for k in LEVELS})
    tmp.replace(path)


def lira_metrics(ckpt, p, seed):
    d = [np.load(lira_path(ckpt, p, seed, k)) for k in range(p["n_models"])]
    y, M, W = d[0]["y"], np.stack([x["margin"] for x in d]), np.stack([x["member"] for x in d])
    assert all((x["y"] == y).all() for x in d) and (W.sum(0) == p["n_models"] // 2).all()
    cy, CW = d[0]["cand_y"], np.stack([x["cand_member"] for x in d])
    S = {k: np.stack([x[k] for x in d]) for k in LEVELS}
    rows = []
    for g, c in (("fraud", 1), ("legit", 0)):
        m, w, cw = M[:, y == c], W[:, y == c], CW[:, cy == c]
        todo = [("loss", m, w), ("lira", lira.scores(m, w), w)]
        for lv in LEVELS:
            q = S[lv][:, cy == c]
            todo += [(lv, q, cw), (f"{lv}_lira", lira.scores(q, cw), cw)]
        for attack, s, w in todo:
            for k in range(len(d)):
                a = mia.attack_metrics(w[k], s[k])
                rows.append({"run_id": f"{lira_path(ckpt, p, seed, k).stem}_{g}_{attack}", "mode": str(p["mode"]),
                             "alpha": float(p["alpha"]), "variant": p["variant"], "seed": seed, "model": k,
                             "rounds": p["rounds"], "n_models": p["n_models"], "group": g, "attack": attack,
                             "auprc_global": float(d[k]["auprc"])}
                            | {q: a[q] for q in ("n_member", "n_nonmember", "auc",
                                                 *[mia.tpr_name(t) for t in mia.FPR_TARGETS])})
    return rows


def xgb_id(run, al, v, s):
    return f"fedxgb_{run.get('dataset', 'ulb')}_a{float(al):g}_{v}_s{s}"


def job_fedxgb(run, params, al, v, s, path):
    from fed_xgb import train_fed_xgb
    cfg = prepare({**run, "alpha": float(al), "variant": v, "seed": s})[0]
    splits, gtest = load_splits(cfg)
    xy = {b: features_of(splits[b]["train"], splits[b]["val"]) for b in splits}
    (xv, yv), (xt, yt) = features_of(pool(splits, "val"), gtest)
    evals = {"val": xv, "test": xt} | {f"val{b}": xy[b][1][0] for b in xy}
    r = train_fed_xgb({b: xy[b][0] for b in xy}, evals, {**params, "y_val": yv}, s)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **r["best"])
    return {"run_id": xgb_id(run, al, v, s), "dataset": cfg["dataset"], "alpha": float(al), "variant": v, "seed": s,
            "auprc": average_precision_score(yt, r["best"]["test"]),
            "auprc_last": average_precision_score(yt, r["last"]["test"]),
            "val_auprc": r["history"][r["best_round"] - 1], "best_round": r["best_round"],
            "stop_round": r["stop_round"], "rounds": params["n_estimators"],
            "n_fraud_train": int(sum(xy[b][0][1].sum() for b in xy))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "ext2.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    a = ap.parse_args()
    cfg = load_config(a.config, a.smoke)
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    ckpt = ROOT / "checkpoints" / ("smoke" if a.smoke else "") / "ext2"
    out.mkdir(parents=True, exist_ok=True)

    for part in a.parts:
        print(f"\n=== {part} ===", flush=True)
        p = cfg["parts"][part]
        run = load_config(ROOT / "configs" / p["base"], a.smoke)["run"] if "base" in p else cfg["run"]
        print(describe_test(run), flush=True)
        if part.startswith("lira"):
            grid = [(s, k, lira_path(ckpt, p, s, k)) for s, k in product(p["seeds"], range(p["n_models"]))]
            run_jobs([(f"lira {p['mode']} seed={s} m={k}", job_lira, (run, p, s, k, f)) for s, k, f in grid
                      if not f.exists()], a.jobs, lambda _: None)
            for s in p["seeds"]:
                upsert(out / "ext2_lira.csv", lira_metrics(ckpt, p, s), LIRA_COLUMNS)
            t = pd.read_csv(out / "ext2_lira.csv")
            print(t.groupby(["mode", "seed", "group", "attack"])[["auc", "tpr_at_fpr_0.01", "tpr_at_fpr_0.001"]]
                  .mean().round(4).to_string())
        elif part.startswith("fedxgb"):
            path, have = out / "ext2_fedxgb.csv", done_ids(out / "ext2_fedxgb.csv")
            jobs = [(xgb_id(run, al, p["variant"], s), job_fedxgb,
                     (run, cfg["baselines"]["xgboost"], al, p["variant"], s,
                      ckpt / f"{xgb_id(run, al, p['variant'], s)}.npz"))
                    for al, s in product(p["alphas"], p["seeds"]) if xgb_id(run, al, p["variant"], s) not in have]
            run_jobs(jobs, a.jobs, lambda r: upsert(path, [r], XGB_COLUMNS))
            print(pd.read_csv(path).groupby(["dataset", "alpha"])[["auprc", "auprc_last", "best_round"]].mean())
        else:
            run = {**run, "rounds": p["rounds"], "variant": p["variant"]}
            if part == "sparkov_mu":
                path = out / "ext2_sparkov_mu.csv"
                grid = [{"alpha": float(p["alpha"]), "seed": s, "strategy": "fedprox", "mu": float(m)}
                        for m, s in product(p["mus"], p["seeds"])]
            else:
                path = out / "ext2_sparkov_runs.csv"
                tune, q = pd.read_csv(out / "ext2_sparkov_mu.csv"), cfg["parts"]["sparkov_mu"]
                if set(zip(tune.mu, tune.seed)) != {(float(m), s) for m, s in product(q["mus"], q["seeds"])}:
                    raise SystemExit("ext2_sparkov_mu.csv chưa đủ lưới: chạy --parts sparkov_mu trước")
                mu = pick_mu(tune)
                print(f"mu đã chọn: {mu:g}")
                grid = [{"alpha": float(al), "seed": s, "strategy": "fedprox", "mu": mu}
                        for al, s in product(p["alphas"], p["seeds"])]
                grid += [{"alpha": float(al), "seed": s, "weighting": "uniform"}
                         for al, s in product(p["uniform_alphas"], p["seeds"])]
            have, cfgs = done_ids(path), [{**run, **g} for g in grid]
            jobs = [(prepare(c)[2], job_fl, (c,)) for c in cfgs if prepare(c)[2] not in have]

            def done(res, part=part, path=path):
                row, banks, val = res
                if part == "sparkov_mu":
                    upsert(path, [{k: row[k] for k in ("mu", "alpha", "variant", "seed", "run_id")}
                                  | {"final_val_auprc": val, "final_test_auprc": row["auprc"]}], MU_COLUMNS)
                else:
                    upsert(path, [row], RUN_COLUMNS)
                    upsert(out / "ext2_sparkov_per_bank.csv", banks, BANK_COLUMNS)

            run_jobs(jobs, a.jobs, done)
            if part == "sparkov_mu":
                t = pd.read_csv(path)
                print(t.groupby("mu").final_val_auprc.agg(["mean", "std", "count"]).to_string())


if __name__ == "__main__":
    main()
