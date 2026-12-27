"""Mốc "local chọn theo validation" (tên cũ "local tốt nhất", đã bỏ vì ở ULB mốc này kém XGBoost local ở
alpha 100 và 1; mã "local_best" trong tên file và run_id giữ nguyên): mỗi (dataset, alpha, seed, ngân hàng),
min20, chọn MLP local bản chính (100 epoch)
hoặc XGBoost local theo AUPRC trên VAL CỦA CHÍNH NGÂN HÀNG ĐÓ, rồi mới chấm test. Không dùng test để chọn.
Hoà (kể cả val không có ca dương): giữ MLP 100 epoch (quy tắc định trước).

Lưu ý thiên lệch: XGBoost local đã dùng chính tập val này để DỪNG SỚM (eval_metric aucpr,
early_stopping_rounds 50, tối đa 600 cây), nên điểm val của XGBoost lạc quan hơn của MLP 100 epoch (không
dùng val). Siêu tham số XGBoost cố định trong configs/e1.yaml từ commit 9ee01aa, repo không có dấu vết tinh
chỉnh. Vì vậy lựa chọn nghiêng về XGBoost. Lựa chọn lệch KHÔNG có nghĩa mốc local mạnh hơn: khi XGBoost được
chọn mà MLP tốt hơn trên test, mốc "local chọn theo validation" yếu hơn mô hình tốt hơn trong hai (nhất là ở alpha 0.1,
val ít ca gian lận). Không suy ra chiều thiên lệch của FL − local từ đây; xem số lần chọn trúng trong
results/local_best_summary.csv.

Cận trên "chọn theo test" (oracle): mỗi ngân hàng lấy mô hình tốt hơn TRÊN TEST. Chỉ là cận để so, dùng test
để chọn nên KHÔNG phải mốc triển khai được.

Điểm val không được lưu trong *_runs.csv, nên script tính lại:
  MLP 100 epoch: nạp checkpoint (checkpoints/e1_local_ep100/, checkpoints/e1_sparkov_local_ep100/), không train.
  XGBoost ULB:   không có checkpoint -> train lại đúng như run_local (75 lần), kiểm tra run_id và AUPRC test
                 trùng results/e1_runs.csv.
  XGBoost Sparkov: nạp checkpoint checkpoints/e1_sparkov/*.joblib, kiểm tra AUPRC trùng e1_sparkov_runs.csv.

    python scripts/local_best.py [--smoke] [--jobs 15]
Ghi results/e1_local_best_runs.csv, e1_local_best_per_bank.csv (ULB) và e1_sparkov_local_best_*.csv (schema
RUN_COLUMNS / BANK_COLUMNS, model = mô hình được chọn), results/local_best_choice.csv (mỗi ngân hàng: điểm val
của cả hai, lựa chọn, AUPRC test, mô hình tốt hơn trên test, cận chọn theo test) và
results/local_best_summary.csv (mỗi (dataset, alpha): số lần chọn mỗi mô hình, số lần hoà, số ca gian lận
trong val, số lần chọn trúng mô hình tốt hơn trên test, AUPRC test trung bình của MLP / XGBoost / lựa chọn /
cận chọn theo test).
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from config import config_hash, hashable, load_config, validate_run  # noqa: E402
from data import load_splits, prepare  # noqa: E402
from metrics import bank_row, evaluate  # noqa: E402
from models import MLP, predict_mlp, train_model  # noqa: E402
from records import BANK_COLUMNS, RUN_COLUMNS, base_row, make_run_id, set_seed  # noqa: E402

RES, CKPT = ROOT / "results", ROOT / "checkpoints"
# dataset: (config XGBoost (E1), config MLP 100 epoch, tiền tố file kết quả, XGBoost có checkpoint không)
CASES = {"ulb": ("e1.yaml", "e1_local_ep100.yaml", "e1_local_best", False),
         "sparkov": ("e1_sparkov.yaml", "e1_sparkov_local_ep100.yaml", "e1_sparkov_local_best", True)}
TOL = 1e-9


def ap(y, p):
    return float(average_precision_score(y, p)) if y.sum() else float("nan")


def job(ds, alpha, seed, smoke):
    torch.set_num_threads(1)
    xcfg_name, mcfg_name, _, xgb_ckpt = CASES[ds]
    xcfg, mcfg = load_config(ROOT / "configs" / xcfg_name), load_config(ROOT / "configs" / mcfg_name)
    run = xcfg["run"] | {"alpha": float(alpha), "variant": "min20", "seed": seed}
    if run != mcfg["run"] | {"alpha": float(alpha), "variant": "min20", "seed": seed}:
        raise SystemExit(f"{ds}: run của {xcfg_name} và {mcfg_name} khác nhau")
    validate_run(run)
    splits, global_test = load_splits(run)
    ref = pd.concat([pd.read_csv(RES / f"{xcfg['experiment']}_runs.csv"),
                     pd.read_csv(RES / f"{mcfg['experiment']}_runs.csv")]).set_index("run_id")
    out = []
    for bank, s in splits.items():
        (xtr, ytr), (xv, yv), (xte, yte), (xb, yb) = prepare(
            s["train"], s["val"], global_test, s["test"], how=run["preprocessing"])
        cand = {}
        for name, cfg in (("mlp", mcfg), ("xgboost", xcfg)):
            params = cfg["baselines"][name]
            run_id = make_run_id("local", name, run, config_hash([hashable(run), params]), bank)
            if run_id not in ref.index:
                raise SystemExit(f"không có {run_id} trong file kết quả")
            if len(np.unique(ytr)) < 2:
                predict, model = (lambda z: np.zeros(len(z))), None
            elif name == "mlp":
                ck = torch.load(CKPT / mcfg["experiment"] / f"{run_id}.pt", weights_only=False)
                model = MLP(xtr.shape[1])
                model.load_state_dict(ck["state_dict"])
                predict = (lambda m: (lambda z: predict_mlp(m, z)))(model)
            elif xgb_ckpt:
                model = joblib.load(CKPT / xcfg["experiment"] / f"{run_id}.joblib")["model"]
                predict = (lambda m: (lambda z: m.predict_proba(z)[:, 1]))(model)
            else:  # train lại đúng như baseline_local.run_local
                set_seed(seed)
                predict, model = train_model(name, xtr, ytr, xv, yv, seed, params)
            pt = predict(xte)
            got = ap(yte, pt)
            if abs(got - ref.loc[run_id, "auprc"]) > TOL:
                raise SystemExit(f"{run_id}: AUPRC test {got} khác file kết quả {ref.loc[run_id, 'auprc']}")
            cand[name] = {"run_id": run_id, "val": ap(yv, predict(xv)), "predict": predict, "pt": pt,
                          "absdiff": abs(got - ref.loc[run_id, "auprc"]), "refit": name == "xgboost" and not xgb_ckpt}
        vm, vx = cand["mlp"]["val"], cand["xgboost"]["val"]
        tie = (np.isnan(vm) and np.isnan(vx)) or vm == vx
        pick = "xgboost" if (not np.isnan(vx)) and (np.isnan(vm) or vx > vm) else "mlp"
        c = cand[pick]
        rid = make_run_id("local", "best", run, config_hash([hashable(run), "best_val_mlp_ep100_xgboost"]), bank)
        row = base_row("local", pick, run, rid) | evaluate(yv, c["predict"](xv), yte, c["pt"])
        row.update(bank=bank, n_fraud_train=int(ytr.sum()), val_auprc=c["val"])
        pb = [bank_row(rid, bank, ytr, yb, c["predict"](xb), run["n_bootstrap"], seed)]
        tm, tx = ap(yte, cand["mlp"]["pt"]), ap(yte, cand["xgboost"]["pt"])
        better = "tie" if tm == tx else ("xgboost" if tx > tm else "mlp")
        choice = {"dataset": ds, "alpha": float(alpha), "seed": seed, "bank_id": bank,
                  "n_fraud_val": int(yv.sum()), "val_mlp_ep100": vm, "val_xgboost": vx, "val_tie": bool(tie),
                  "chosen": pick, "test_mlp_ep100": tm, "test_xgboost": tx, "test_chosen": row["auprc"],
                  "test_better": better, "chosen_is_better": better in (pick, "tie"),
                  "test_oracle_bound": max(tm, tx), "xgboost_refit": cand["xgboost"]["refit"],
                  "check_absdiff_mlp": cand["mlp"]["absdiff"], "check_absdiff_xgboost": cand["xgboost"]["absdiff"],
                  "run_id": rid}
        out.append((row, pb, choice))
    return ds, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser()
    a.add_argument("--smoke", action="store_true", help="1 seed, alpha 1, không ghi file")
    a.add_argument("--jobs", type=int, default=1)
    a.add_argument("--datasets", nargs="+", default=list(CASES))
    a = a.parse_args()
    grid = [(ds, al, sd) for ds in a.datasets for al in ((1,) if a.smoke else (100, 1, 0.1))
            for sd in ((0,) if a.smoke else range(5))]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(job, *zip(*grid), [a.smoke] * len(grid)))
    choices = pd.DataFrame([c for _, out in res for _, _, c in out])
    summ = summary(choices)
    with pd.option_context("display.width", 250):
        print(summ.round(4).to_string(index=False))
    print("test_oracle_bound = chọn theo TEST: chỉ là cận trên, không phải mốc triển khai.")
    for ds, g in choices.groupby("dataset", sort=False):
        rf = g[g.xgboost_refit]
        print(f"Kiểm tra {ds}: XGBoost train lại {len(rf)} lần, |lệch AUPRC test| tối đa "
              f"{rf.check_absdiff_xgboost.max() if len(rf) else float('nan'):.1e} (tối đa cho phép {TOL:g}); "
              f"nạp checkpoint: XGBoost {len(g) - len(rf)}, MLP {len(g)}, lệch tối đa "
              f"{np.max(np.r_[g.check_absdiff_mlp, g[~g.xgboost_refit].check_absdiff_xgboost]):.1e}")
    if a.smoke:
        print("smoke: không ghi file")
        return
    for ds in a.datasets:
        prefix = CASES[ds][2]
        rows = [r for d, out in res if d == ds for r, _, _ in out]
        banks = [b for d, out in res if d == ds for _, pb, _ in out for b in pb]
        pd.DataFrame(rows).reindex(columns=RUN_COLUMNS).to_csv(RES / f"{prefix}_runs.csv", index=False)
        pd.DataFrame(banks).reindex(columns=BANK_COLUMNS).to_csv(RES / f"{prefix}_per_bank.csv", index=False)
    choices.to_csv(RES / "local_best_choice.csv", index=False)
    summ.to_csv(RES / "local_best_summary.csv", index=False)
    print("Đã lưu:", ", ".join(f"{CASES[d][2]}_*.csv" for d in a.datasets),
          "local_best_choice.csv và local_best_summary.csv")


def summary(ch: pd.DataFrame) -> pd.DataFrame:
    """Mỗi (dataset, alpha): số lần chọn, hoà, ca gian lận trong val, chọn trúng, AUPRC test trung bình."""
    return ch.groupby(["dataset", "alpha"], sort=False).agg(
        n=("chosen", "size"),
        n_chose_mlp=("chosen", lambda s: int((s == "mlp").sum())),
        n_chose_xgboost=("chosen", lambda s: int((s == "xgboost").sum())),
        n_val_tie=("val_tie", "sum"),
        n_fraud_val_median=("n_fraud_val", "median"), n_fraud_val_min=("n_fraud_val", "min"),
        n_fraud_val_max=("n_fraud_val", "max"),
        n_test_better_mlp=("test_better", lambda s: int((s == "mlp").sum())),
        n_test_better_xgboost=("test_better", lambda s: int((s == "xgboost").sum())),
        n_chosen_is_better=("chosen_is_better", "sum"),
        test_mlp_ep100=("test_mlp_ep100", "mean"), test_xgboost=("test_xgboost", "mean"),
        test_chosen=("test_chosen", "mean"), test_oracle_bound=("test_oracle_bound", "mean")).reset_index()


if __name__ == "__main__":
    main()
