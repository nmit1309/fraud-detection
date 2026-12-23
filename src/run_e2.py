"""E2: FL trên dữ liệu non-IID. Các phần chạy theo thứ tự trong configs/e2.yaml (mục parts).

    python src/run_e2.py --smoke                 # 2 vòng, 1 seed, ghi vào results/smoke/
    python src/run_e2.py --jobs 8                # chạy thật mọi phần
    python src/run_e2.py --parts gain --jobs 8   # chỉ một phần

Phần:
  gain     chạy lại FedAvg của E1 + MLP local (bản trong parts.gain.local_config, mặc định bản chính
           100 epoch) và kiểm tra trùng file kết quả của chúng, ghi e2_bank_gain.csv (hoặc parts.gain.out),
           e2_drift.csv và e2_fedavg_repro_check.csv
  sweep    FedProx với từng mu tại một ô, chọn mu theo AUPRC val gộp ở vòng cuối,
           ghi e2_fedprox_mu_sweep.csv
  fedprox  FedProx với mu đã chọn trên cả lưới, ghi e2_fedprox.csv
  uniform  FedAvg với weighting=uniform (1/K mỗi ngân hàng), chẩn đoán giả thuyết "bị lấn át"

Mọi lần chạy FL của sweep/fedprox còn được ghi vào e2_runs.csv, e2_per_bank.csv,
e2_history.csv (schema E1) và e2_drift.csv.
"""
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from baseline_local import run_local
from config import load_config
from data import ROOT, check_output_name, describe_test
from fed import bank_data, run_federated
from metrics import bootstrap_auprc_diff
from models import MLP, predict_mlp
from records import BANK_COLUMNS, DRIFT_COLUMNS, HISTORY_COLUMNS, RUN_COLUMNS, upsert

GAIN_COLUMNS = [
    "alpha", "variant", "seed", "bank_id", "n_train", "n_fraud_train", "n_fraud_test",
    "gain_global", "fedavg_auprc_global", "local_auprc_global",          # CHỈ SỐ CHÍNH
    "gain_own", "gain_own_ci_low", "gain_own_ci_high", "fedavg_auprc_own", "local_auprc_own",
    "fedavg_run_id", "local_run_id",
]


def drift_rows(res, setting):
    c = res["config"]
    return [d | {"setting": setting, "alpha": c["alpha"], "variant": c["variant"], "mu": c["mu"]}
            for d in res["drift"]]


def ap(y, p):
    return float(average_precision_score(y, p)) if y.sum() else float("nan")


def job_gain(run_cfg, mlp_params):
    """FedAvg và MLP local của một (alpha, variant, seed), giống hệt E1, kèm dự đoán theo ngân hàng."""
    if run_cfg["preprocessing"] != "fixed":
        raise ValueError("gain cần preprocessing=fixed (cùng đặc trưng cho FedAvg và local)")
    fed = run_federated(run_cfg)
    local = run_local(run_cfg, {"models": ["mlp"], "mlp": mlp_params})
    _, _, bank_test, _ = bank_data(run_cfg)
    model = MLP(next(iter(bank_test.values()))[0].shape[1])
    model.load_state_dict(fed["state"])
    rows, fed_bank = [], {r["bank_id"]: r for r in fed["per_bank"]}
    for loc in local:
        b = loc["row"]["bank"]
        pb = fed_bank[b]
        xb, yb = bank_test[b]
        pf = predict_mlp(model, xb)
        pl = predict_mlp(loc["model"], xb) if loc["model"] is not None else np.zeros(len(yb))
        ci = (bootstrap_auprc_diff(yb, pf, pl, run_cfg["n_bootstrap"], run_cfg["seed"])
              if yb.sum() else (float("nan"),) * 2)
        rows.append({"alpha": run_cfg["alpha"], "variant": run_cfg["variant"],
                     "seed": run_cfg["seed"], "bank_id": b, "n_train": pb["n_train"],
                     "n_fraud_train": pb["n_fraud_train"], "n_fraud_test": int(yb.sum()),
                     "fedavg_auprc_global": fed["row"]["auprc"],
                     "local_auprc_global": loc["row"]["auprc"],
                     "fedavg_auprc_own": ap(yb, pf), "local_auprc_own": ap(yb, pl),
                     "gain_own_ci_low": ci[0], "gain_own_ci_high": ci[1],
                     "fedavg_run_id": fed["row"]["run_id"], "local_run_id": loc["row"]["run_id"]})
    return {"gain": rows, "drift": drift_rows(fed, "fedavg"), "history": fed["history"]}


def finish_gain(results, out, smoke, local_name="e1", gain_name="e2_bank_gain"):
    """Ghép kết quả, đối chiếu với E1 (FedAvg) và với {local_name}_*.csv (MLP local) rồi ghi
    {gain_name}.csv và e2_fedavg_repro_check.csv."""
    g = pd.DataFrame([r for res in results for r in res["gain"]])
    hist = pd.DataFrame([h for res in results for h in res["history"]])
    if not smoke:  # chạy thật: số chạy lại phải trùng E1, rồi lấy đúng số trong file E1
        names = ["e1"] + ([local_name] if local_name != "e1" else [])
        e1 = pd.concat([pd.read_csv(ROOT / "results" / f"{n}_runs.csv") for n in names])
        e1 = e1.set_index("run_id")["auprc"]
        e1b = pd.concat([pd.read_csv(ROOT / "results" / f"{n}_per_bank.csv") for n in names])
        e1b = e1b.set_index(["run_id", "bank_id"])["auprc"]
        ref = pd.DataFrame({
            "fedavg_auprc_global": g.fedavg_run_id.map(e1),
            "local_auprc_global": g.local_run_id.map(e1),
            "fedavg_auprc_own": [e1b.get((r, b)) for r, b in zip(g.fedavg_run_id, g.bank_id)],
            "local_auprc_own": [e1b.get((r, b)) for r, b in zip(g.local_run_id, g.bank_id)]})
        diff = (ref - g[ref.columns]).abs().max()
        miss = ref.isna() & g[ref.columns].notna()
        print("Chênh lệch lớn nhất so với E1:\n" + diff.to_string())
        if miss.any().any() or (diff > 1e-9).any():
            raise SystemExit(f"Chạy lại không trùng {names}: dừng, không ghi {gain_name}.csv")
        g[ref.columns] = ref
        e1h = pd.read_csv(ROOT / "results" / "e1_history.csv")
        m = hist.merge(e1h, on=["run_id", "round"], suffixes=("", "_e1"))
        if len(m) != len(hist):
            raise SystemExit("Thiếu history E1 cho một số lần chạy lại")
        check = (m.assign(d=(m.test_auprc - m.test_auprc_e1).abs())
                 .groupby("run_id").agg(max_abs_diff_test_auprc=("d", "max"),
                                         final_test_auprc=("test_auprc", "last")).reset_index())
        check.to_csv(out / "e2_fedavg_repro_check.csv", index=False)
        print(f"History FedAvg: {len(check)} lần chạy, chênh lệch AUPRC test theo vòng lớn nhất "
              f"{check.max_abs_diff_test_auprc.max():.2e}")
    g["gain_global"] = g.fedavg_auprc_global - g.local_auprc_global
    g["gain_own"] = g.fedavg_auprc_own - g.local_auprc_own
    g = g[GAIN_COLUMNS].sort_values(["variant", "alpha", "seed", "bank_id"],
                                    ascending=[True, False, True, True])
    g.to_csv(out / f"{gain_name}.csv", index=False)
    print("Đã lưu:", out / f"{gain_name}.csv")


def job_fl(run_cfg):
    res = run_federated(run_cfg)
    setting = res["row"]["setting"]
    return {"row": res["row"], "per_bank": res["per_bank"], "history": res["history"],
            "drift": drift_rows(res, setting)}


def save_fl(res, out):
    upsert(out / "e2_runs.csv", [res["row"]], RUN_COLUMNS)
    upsert(out / "e2_per_bank.csv", res["per_bank"], BANK_COLUMNS)
    upsert(out / "e2_history.csv", res["history"], HISTORY_COLUMNS)
    upsert(out / "e2_drift.csv", res["drift"], DRIFT_COLUMNS)


def finish_sweep(results, out):
    """Chọn mu có AUPRC val gộp cao nhất ở vòng cuối (hoà thì lấy mu nhỏ hơn)."""
    rows = [{"mu": r["row"]["mu"], "alpha": r["row"]["alpha"], "variant": r["row"]["variant"],
             "seed": r["row"]["seed"], "final_val_auprc": r["history"][-1]["val_auprc"],
             "best_val_auprc": r["row"]["val_auprc"], "best_round": r["row"]["best_round"],
             "final_test_auprc": r["row"]["auprc"], "run_id": r["row"]["run_id"]}
            for r in results]
    df = pd.DataFrame(rows).sort_values("mu").reset_index(drop=True)
    best = df.sort_values(["final_val_auprc", "mu"], ascending=[False, True]).index[0]
    df["selected"] = df.index == best
    df.to_csv(out / "e2_fedprox_mu_sweep.csv", index=False)
    print(df.drop(columns="run_id").to_string(index=False))
    print(f"mu đã chọn: {df.mu[best]:g}")


def chosen_mu(part_cfg, out):
    if part_cfg.get("mu") is not None:
        return float(part_cfg["mu"])
    path = out / "e2_fedprox_mu_sweep.csv"
    if not path.exists():
        raise SystemExit(f"Chưa có {path}: chạy --parts sweep trước, hoặc đặt parts.fedprox.mu")
    df = pd.read_csv(path)
    return float(df.loc[df.selected, "mu"].iloc[0])


def run_job(part, run_cfg, extra):
    """Chạy trong tiến trình con. Trả về (kết quả, cảnh báo)."""
    torch.set_num_threads(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = {"gain": job_gain, "fl": job_fl}[part](run_cfg, *extra)
    return res, sorted({f"{w.category.__name__}: {w.message}" for w in caught})


def run_jobs(jobs, n_proc, on_done):
    """jobs: [(nhãn, part, run_cfg, extra)]. Một job lỗi không làm mất job khác."""
    start, failed = time.time(), []
    with ProcessPoolExecutor(n_proc) as ex:
        futures = {ex.submit(run_job, p, c, e): label for label, p, c, e in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            label = futures[fut]
            try:
                res, warns = fut.result()
            except Exception as e:
                failed.append(label)
                print(f"LỖI {label}: {e!r}", flush=True)
                continue
            on_done(res)
            print(f"[{i}/{len(jobs)} {time.time() - start:.0f}s] {label}", flush=True)
            for w in warns:
                if "không có gian lận trong test" not in w and "No positive class" not in w:
                    print("   CẢNH BÁO", w, flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} lần chạy lỗi: {failed}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--config", default=str(ROOT / "configs" / "e2.yaml"))
    ap_.add_argument("--smoke", action="store_true")
    ap_.add_argument("--jobs", type=int, default=1)
    ap_.add_argument("--parts", nargs="+", help="mặc định: mọi phần trong config, theo thứ tự")
    ap_.add_argument("--seeds", type=int, nargs="+")
    a = ap_.parse_args()

    cfg = load_config(a.config, a.smoke)
    grid, run, parts = cfg["grid"], cfg["run"], cfg["parts"]
    if a.seeds:
        grid["seeds"] = a.seeds
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    check_output_name(run, "e2")
    print(describe_test(run))

    for part in a.parts or list(parts):
        print(f"\n=== {part} ===", flush=True)
        if part == "gain":
            results, pg = [], parts["gain"] or {}
            # tham số MLP local và tên file đối chiếu lấy từ config của bản local (mặc định e1.yaml)
            lcfg = (load_config(ROOT / "configs" / pg["local_config"], a.smoke)
                    if pg.get("local_config") else cfg)
            local_name = lcfg["experiment"]
            print(f"MLP local: {local_name}, {lcfg['baselines']['mlp']}")
            jobs = [(f"gain alpha={al:g} {v} seed={sd}", "gain",
                     {**run, "alpha": float(al), "variant": v, "seed": sd},
                     (lcfg["baselines"]["mlp"],))
                    for al, v, sd in product(grid["alphas"], grid["variants"], grid["seeds"])]

            def done(res):
                results.append(res)
                upsert(out / "e2_drift.csv", res["drift"], DRIFT_COLUMNS)

            run_jobs(jobs, a.jobs, done)
            finish_gain(results, out, a.smoke, local_name, pg.get("out", "e2_bank_gain"))
        elif part == "sweep":
            p, results = parts["sweep"], []
            jobs = [(f"sweep mu={mu:g}", "fl",
                     {**run, "alpha": float(p["alpha"]), "variant": p["variant"], "seed": p["seed"],
                      "strategy": "fedprox", "mu": float(mu)}, ())
                    for mu in p["mus"]]

            def done(res):
                results.append(res)
                save_fl(res, out)

            run_jobs(jobs, a.jobs, done)
            finish_sweep(results, out)
        elif part == "fedprox":
            mu = chosen_mu(parts["fedprox"], out)
            print(f"mu = {mu:g}")
            rows = []
            jobs = [(f"fedprox mu={mu:g} alpha={al:g} {v} seed={sd}", "fl",
                     {**run, "alpha": float(al), "variant": v, "seed": sd,
                      "strategy": "fedprox", "mu": mu}, ())
                    for al, v, sd in product(grid["alphas"], grid["variants"], grid["seeds"])]

            def done(res):
                rows.append(res["row"])
                save_fl(res, out)

            run_jobs(jobs, a.jobs, done)
            upsert(out / "e2_fedprox.csv", rows, RUN_COLUMNS)
            print("Đã lưu:", out / "e2_fedprox.csv")
        elif part == "uniform":
            p = parts["uniform"]
            jobs = [(f"uniform alpha={al:g} {v} seed={sd}", "fl",
                     {**run, "alpha": float(al), "variant": v, "seed": sd,
                      "weighting": "uniform"}, ())
                    for al, v, sd in product(p["alphas"], p["variants"], grid["seeds"])]
            run_jobs(jobs, a.jobs, lambda res: save_fl(res, out))
            print("Đã lưu:", out / "e2_runs.csv", "(setting = fedavg_uniform)")
        else:
            raise SystemExit(f"Phần không hợp lệ: {part}")


if __name__ == "__main__":
    main()
