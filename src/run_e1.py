"""E1: chạy toàn bộ baseline tập trung, local-only và FedAvg theo config.

    python src/run_e1.py --smoke                 # 2 vòng, 1 seed, ghi vào results/smoke/
    python src/run_e1.py --jobs 4                # chạy thật
    python src/run_e1.py --alphas 100 --preprocessing standard --name e1_prepcheck

Kết quả: results/{name}_runs.csv, {name}_per_bank.csv, {name}_history.csv và checkpoints/{name}/.
"""
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import joblib
import torch

from baseline_central import run_central
from baseline_local import run_local
from config import load_config
from data import ROOT, global_test_index, load_ulb
from fed import run_federated
from records import BANK_COLUMNS, HISTORY_COLUMNS, RUN_COLUMNS, upsert


def save_checkpoint(res, folder) -> None:
    """E4 tái tạo lại đúng tập train của từng ngân hàng bằng load_splits(config)."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": res["row"]["run_id"], "config": res["config"]}
    model = res.get("model")
    if "state" in res or isinstance(model, torch.nn.Module):
        state = res["state"] if "state" in res else model.state_dict()
        torch.save({**meta, "state_dict": state}, folder / f"{meta['run_id']}.pt")
    elif model is not None:  # None: ngân hàng không có gian lận để học
        joblib.dump({**meta, "model": model}, folder / f"{meta['run_id']}.joblib")


def run_job(setting, run_cfg, baselines, ckpt_dir):
    """Một (setting, alpha, variant, seed), chạy trong tiến trình con."""
    torch.set_num_threads(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if setting == "fedavg":
            results = [run_federated(run_cfg)]
        else:
            run = {"central": run_central, "local": run_local}[setting]
            results = run(run_cfg, baselines)
    for r in results:
        save_checkpoint(r, ckpt_dir)
    rows = [r["row"] for r in results]
    banks = [b for r in results for b in r["per_bank"]]
    hist = [h for r in results for h in r["history"]]
    return rows, banks, hist, sorted({f"{w.category.__name__}: {w.message}" for w in caught})


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "e1.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--name", help="tên file kết quả, mặc định lấy experiment trong config")
    # ghi đè config khi chỉ cần chạy một phần
    ap.add_argument("--settings", nargs="+", choices=["central", "local", "fedavg"])
    ap.add_argument("--alphas", type=float, nargs="+")
    ap.add_argument("--variants", nargs="+", choices=["min20", "pure"])
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--preprocessing", choices=["fixed", "standard"])
    a = ap.parse_args()

    cfg = load_config(a.config, a.smoke)
    grid, run = cfg["grid"], cfg["run"]
    for k in ("settings", "alphas", "variants", "seeds"):
        if getattr(a, k):
            grid[k] = getattr(a, k)
    if a.preprocessing:
        run["preprocessing"] = a.preprocessing
    name = a.name or cfg["experiment"]
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    ckpt = ROOT / "checkpoints" / ("smoke" if a.smoke else "") / name

    # tạo/kiểm tra file test toàn cục trước khi mở tiến trình con
    idx = global_test_index(load_ulb(), run["split_seed"], run["global_test_frac"])
    print(f"Test toàn cục: {len(idx)} dòng, {int(load_ulb().loc[idx, 'Class'].sum())} gian lận")

    jobs = [(s, {**run, "alpha": float(al), "variant": v, "seed": sd}, cfg["baselines"], ckpt)
            for s, al, v, sd in product(grid["settings"], grid["alphas"], grid["variants"],
                                        grid["seeds"])]
    start, failed = time.time(), []
    with ProcessPoolExecutor(a.jobs) as ex:
        futures = {ex.submit(run_job, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            s, c, *_ = futures[fut]
            label = f"{s} alpha={c['alpha']:g} {c['variant']} seed={c['seed']}"
            try:
                rows, banks, hist, warns = fut.result()
            except Exception as e:  # một lần chạy lỗi không làm mất các lần khác
                failed.append(label)
                print(f"LỖI {label}: {e!r}", flush=True)
                continue
            upsert(out / f"{name}_runs.csv", rows, RUN_COLUMNS)
            upsert(out / f"{name}_per_bank.csv", banks, BANK_COLUMNS)
            upsert(out / f"{name}_history.csv", hist, HISTORY_COLUMNS)
            print(f"[{i}/{len(jobs)} {time.time() - start:.0f}s] {label}", flush=True)
            for w in warns:
                print("   CẢNH BÁO", w, flush=True)
    print("Đã lưu:", out / f"{name}_*.csv")
    if failed:
        raise SystemExit(f"{len(failed)} lần chạy lỗi: {failed}")


if __name__ == "__main__":
    main()
