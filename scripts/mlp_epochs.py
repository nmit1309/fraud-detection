"""Chẩn đoán (không đổi giao thức): MLP dừng sớm (patience 5 theo AUPRC val) train bao nhiêu epoch thực
tế, có chạm trần epoch không. MLP tập trung và MLP local (từng ngân hàng), min20, alpha {100, 1, 0.1},
seed 0–4. Train lại đúng như run_central / run_local, kiểm tra run_id và AUPRC trùng số đã ghi.

  ulb             e1.yaml, trần 30. Tập trung: bản dừng sớm (results/legacy/central_mlp_earlystop_e1_runs.csv)
  sparkov         e1_sparkov.yaml, trần 30 (results/e1_sparkov_runs.csv)
  sparkov_ep100   e1_sparkov_ep100.yaml, trần 100 (results/e1_sparkov_ep100_runs.csv)
Ghi results/mlp_epochs.csv (mỗi lần train một dòng) và results/mlp_epochs_summary.csv.

    python scripts/mlp_epochs.py [--cases ulb sparkov sparkov_ep100] [--jobs 8]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from baseline_central import run_central  # noqa: E402
from baseline_local import run_local  # noqa: E402
from config import load_config, merge  # noqa: E402

RES = ROOT / "results"
CASES = {  # config, file tham chiếu của central, của local
    "ulb": ("e1.yaml", RES / "legacy" / "central_mlp_earlystop_e1_runs.csv", RES / "e1_runs.csv"),
    "sparkov": ("e1_sparkov.yaml", RES / "e1_sparkov_runs.csv", RES / "e1_sparkov_runs.csv"),
    "sparkov_ep100": ("e1_sparkov_ep100.yaml", RES / "e1_sparkov_ep100_runs.csv",
                      RES / "e1_sparkov_ep100_runs.csv"),
}


def one(case, setting, alpha, seed):
    import torch
    torch.set_num_threads(1)
    cfg = load_config(ROOT / "configs" / CASES[case][0])
    run = cfg["run"] | {"alpha": float(alpha), "variant": "min20", "seed": seed}
    b = merge(cfg["baselines"], {"models": ["mlp"]})
    if case == "ulb":  # MLP tập trung bản chính của ULB = dừng sớm, cùng tham số với MLP local
        b = merge(b, {"central_overrides": {"mlp": {"epochs": b["mlp"]["epochs"], "patience": b["mlp"]["patience"]}}})
    cap = merge(b["mlp"], b["central_overrides"].get("mlp", {}))["epochs"] if setting == "central" else b["mlp"]["epochs"]
    res = (run_central if setting == "central" else run_local)(run, b)
    return [{"case": case, "setting": setting, "alpha": alpha, "seed": seed, "bank": r["row"].get("bank"),
             "run_id": r["row"]["run_id"], "auprc": r["row"]["auprc"], "cap": cap,
             "epochs_run": r["model"].epochs_run if r["model"] is not None else None,
             "best_epoch": r["model"].best_epoch if r["model"] is not None else None} for r in res]


def check(t, case):
    for setting, ref_path in zip(("central", "local"), CASES[case][1:]):
        ref = pd.read_csv(ref_path, float_precision="round_trip")
        ref = ref[(ref.setting == setting) & (ref.model == "mlp")].set_index("run_id").auprc
        sub = t[(t.case == case) & (t.setting == setting)]
        miss = sorted(set(sub.run_id) - set(ref.index))
        diff = max((abs(x - ref[i]) for i, x in zip(sub.run_id, sub.auprc) if i in ref), default=float("nan"))
        print(f"{case} {setting}: so với {ref_path.name}: thiếu {len(miss)} run_id, lệch AUPRC tối đa {diff:.1e}")
        if miss or diff > 1e-9:
            raise SystemExit(f"{case} {setting}: không tái tạo được kết quả đã ghi")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    grid = [(c, s, al, sd) for c in a.cases for s in ("central", "local") for al in (100, 1, 0.1) for sd in range(5)]
    with ProcessPoolExecutor(a.jobs) as ex:
        t = pd.DataFrame([r for rows in ex.map(one, *zip(*grid)) for r in rows])
    for c in a.cases:
        check(t, c)
    path = RES / "mlp_epochs.csv"
    if path.exists():  # giữ các case không chạy lần này
        old = pd.read_csv(path)
        t = pd.concat([old[~old.case.isin(a.cases)], t], ignore_index=True)
    t.to_csv(path, index=False)
    t["at_cap"] = t.epochs_run == t.cap
    s = (t.groupby(["case", "setting", "alpha"], sort=False)
         .agg(n=("run_id", "size"), cap=("cap", "first"), n_at_cap=("at_cap", "sum"),
              epochs_mean=("epochs_run", "mean"), epochs_min=("epochs_run", "min"),
              epochs_max=("epochs_run", "max"), best_epoch_mean=("best_epoch", "mean"),
              best_epoch_median=("best_epoch", "median"), best_epoch_max=("best_epoch", "max"))
         .reset_index())
    s.to_csv(RES / "mlp_epochs_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(s.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
