"""E3: FedAvg với DP-SGD mức mẫu. Các phần chạy theo thứ tự trong configs/e3.yaml (mục parts).

    python src/run_e3.py --smoke                    # 2 vòng, lưới nhỏ, ghi vào results/smoke/
    python src/run_e3.py --parts tune check --jobs 8
    python src/run_e3.py --parts off main --jobs 8

Phần:
  tune   chọn (C, lr, batch) ở epsilon = 4, alpha = 1, min20, seed 99 theo AUPRC VAL gộp ở
         vòng cuối; ghi results/e3_tuning.csv (kèm tỉ lệ gradient bị cắt theo nhãn, vòng đầu
         và vòng cuối). Seed 99 tách khỏi seed đánh giá 0–4.
  select chọn lại từ e3_tuning.csv có sẵn (ví dụ sau khi đổi select_batches), không train.
  check  cấu hình đã chọn ở epsilon = 1, seed 99; sụp thì DỪNG trước lưới chính.
         --candidates 3,0.001,2048 1,0.001,512: thử thêm cấu hình khác (vẫn ghi kind=check).
  off    FedAvg không DP với (lr, batch) đã chọn, chỉ khi khác E1 (lr 0.001, batch 512).
  sens   phụ lục độ nhạy: max_grad_norm khác (mặc định 3), cùng lr/batch, các epsilon x seeds;
         ghi vào e3_sens_*.csv, checkpoint ở checkpoints/e3_sens/.
  main   lưới modes x alphas x seeds với (C, lr, batch) cố định. Mode off = FedAvg E1 (chạy lại
         để có checkpoint, phải trùng E1 tới 1e-9). Bỏ qua lần chạy đã có trong e3_runs.csv
         và có checkpoint.

Kết quả: e3_runs.csv (schema chuẩn), e3_per_bank.csv, e3_history.csv, e3_eps_by_round.csv,
e3_clip.csv; checkpoint vòng cuối ở checkpoints/e3/ (không commit).
Mô hình báo cáo luôn là mô hình VÒNG CUỐI.
"""
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import pandas as pd
import torch

from config import load_config
from data import ROOT, global_test_index, load_ulb
from fed import bank_data, prepare, run_federated
from records import (BANK_COLUMNS, CLIP_COLUMNS, DP_EPS_COLUMNS, HISTORY_COLUMNS, RUN_COLUMNS,
                     upsert)
from run_e1 import save_checkpoint

TUNING_COLUMNS = [
    "kind", "alpha", "variant", "seed", "target_epsilon", "max_grad_norm", "lr", "batch_size",
    "final_val_auprc", "final_test_auprc", "best_val_auprc", "eps_actual_max", "collapsed",
    "clip_frac_fraud_first", "clip_frac_legit_first", "clip_frac_fraud_last",
    "clip_frac_legit_last", "sec_per_round", "selected", "run_id",
]
E1_LR, E1_BATCH = 0.001, 512


def mode_cfg(run, mode, chosen, delta):
    """Config của một mode. off = FedAvg E1 nguyên vẹn (lr, batch của e1.yaml)."""
    if mode == "off":
        return dict(run)
    base = run | {"lr": chosen["lr"], "batch_size": chosen["batch_size"],
                  "max_grad_norm": chosen["max_grad_norm"]}
    if mode == "clip_only":
        return base | {"dp_mode": "clip_only", "dp": False}
    return base | {"dp_mode": "dp", "dp": True, "delta": delta, "target_epsilon": float(mode)}


def clip_fracs(clip_history, rnd):
    rows = [c for c in clip_history if c["round"] == rnd]
    f = sum(c["n_fraud"] for c in rows)
    lg = sum(c["n_legit"] for c in rows)
    return (sum(c["n_fraud_clipped"] for c in rows) / f if f else float("nan"),
            sum(c["n_legit_clipped"] for c in rows) / lg if lg else float("nan"))


def base_rate(run_cfg):
    return float(bank_data(prepare(run_cfg)[0])[3][1].mean())


def job(run_cfg, ckpt_dir):
    """Một lần chạy FL trong tiến trình con; lưu checkpoint nếu ckpt_dir khác None."""
    torch.set_num_threads(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        res = run_federated(run_cfg)
        sec = (time.perf_counter() - start) / res["config"]["rounds"]
    if ckpt_dir is not None:
        save_checkpoint(res, ckpt_dir)
    res.pop("state")
    warns = sorted({f"{w.category.__name__}: {w.message}" for w in caught
                    if "không có gian lận" not in str(w.message)
                    and "Optimal order is the largest alpha" not in str(w.message)})
    return res | {"sec_per_round": sec}, warns


def run_jobs(jobs, n_proc, on_done):
    """jobs: [(nhãn, run_cfg, ckpt_dir)]. Một job lỗi không làm mất job khác."""
    start, failed = time.time(), []
    with ProcessPoolExecutor(n_proc) as ex:
        futures = {ex.submit(job, c, d): label for label, c, d in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            label = futures[fut]
            try:
                res, warns = fut.result()
            except Exception as e:
                failed.append(label)
                print(f"LỖI {label}: {e!r}", flush=True)
                continue
            on_done(res)
            print(f"[{i}/{len(jobs)} {time.time() - start:.0f}s] {label}: AUPRC {res['row']['auprc']:.4f}"
                  f", eps_max {res['row']['eps_actual_max']:.3g}, {res['sec_per_round']:.2f}s/vòng",
                  flush=True)
            for w in warns:
                print("   CẢNH BÁO", w, flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} lần chạy lỗi: {failed}")


def tuning_row(res, kind, rate):
    r, c = res["row"], res["config"]
    last = c["rounds"]
    ff, lf = clip_fracs(res["dp"]["clip_history"], 1)
    fl, ll = clip_fracs(res["dp"]["clip_history"], last)
    return {"kind": kind, "alpha": c["alpha"], "variant": c["variant"], "seed": c["seed"],
            "target_epsilon": c["target_epsilon"], "max_grad_norm": c["max_grad_norm"],
            "lr": c["lr"], "batch_size": c["batch_size"],
            "final_val_auprc": res["history"][-1]["val_auprc"], "final_test_auprc": r["auprc"],
            "best_val_auprc": r["val_auprc"], "eps_actual_max": r["eps_actual_max"],
            "collapsed": r["auprc"] <= 2 * rate,
            "clip_frac_fraud_first": ff, "clip_frac_legit_first": lf,
            "clip_frac_fraud_last": fl, "clip_frac_legit_last": ll,
            "sec_per_round": res["sec_per_round"], "selected": False, "run_id": r["run_id"]}


def select(t, p):
    """Chọn trên AUPRC VAL gộp ở vòng cuối (hoà thì C, lr, batch nhỏ hơn), chỉ trong các batch
    của select_batches (batch phải khả thi, tức batch <= n_i, ở MỌI ô của lưới chính)."""
    ok = t[(t.kind == "tune") & t.batch_size.isin(p.get("select_batches", p["batches"]))]
    best = ok.sort_values(["final_val_auprc", "max_grad_norm", "lr", "batch_size"],
                          ascending=[False, True, True, True]).index[0]
    return t.assign(selected=t.index == best)


def load_tuning(out):
    path = out / "e3_tuning.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=TUNING_COLUMNS)


def chosen_cfg(cfg, out):
    c = cfg["chosen"]
    if all(c[k] is not None for k in ("max_grad_norm", "lr", "batch_size")):
        return dict(c)
    t = load_tuning(out)
    sel = t[(t.kind == "tune") & t.selected]
    if len(sel) != 1:
        raise SystemExit("Chưa có cấu hình được chọn: chạy --parts tune trước")
    s = sel.iloc[0]
    return {"max_grad_norm": float(s.max_grad_norm), "lr": float(s.lr), "batch_size": int(s.batch_size)}


def save_main(res, out, name="e3"):
    upsert(out / f"{name}_runs.csv", [res["row"]], RUN_COLUMNS)
    upsert(out / f"{name}_per_bank.csv", res["per_bank"], BANK_COLUMNS)
    upsert(out / f"{name}_history.csv", res["history"], HISTORY_COLUMNS)
    upsert(out / f"{name}_eps_by_round.csv", res["dp"]["eps_history"], DP_EPS_COLUMNS)
    upsert(out / f"{name}_clip.csv", res["dp"]["clip_history"], CLIP_COLUMNS)


def pending(jobs, out, ckpt, name):
    """Bỏ các job đã có trong {name}_runs.csv và có checkpoint (chạy tiếp sau khi dừng)."""
    path = out / f"{name}_runs.csv"
    done = set(pd.read_csv(path).run_id) if path.exists() else set()
    todo = [j for j in jobs if not (prepare(j[1])[2] in done and (ckpt / f"{prepare(j[1])[2]}.pt").exists())]
    print(f"{len(todo)} lần chạy, bỏ qua {len(jobs) - len(todo)} đã có")
    return todo


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "e3.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--parts", nargs="+", help="mặc định: mọi phần trong config, theo thứ tự")
    ap.add_argument("--candidates", nargs="+", metavar="C,LR,BATCH",
                    help="phần check: các cấu hình cần thử (mặc định: cấu hình đã chọn)")
    a = ap.parse_args()

    cfg = load_config(a.config, a.smoke)
    grid, run, parts = cfg["grid"], cfg["run"], cfg["parts"]
    delta, tune_delta = float(cfg["dp"]["delta"]), float(cfg["dp"]["tune_delta"])
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    ckpt = ROOT / "checkpoints" / ("smoke" if a.smoke else "") / "e3"
    out.mkdir(parents=True, exist_ok=True)
    idx = global_test_index(load_ulb(), run["split_seed"], run["global_test_frac"])
    print(f"Test toàn cục: {len(idx)} dòng")

    for part in a.parts or list(parts):
        print(f"\n=== {part} ===", flush=True)
        if part == "select":  # chọn lại từ e3_tuning.csv, không train
            t = select(load_tuning(out), parts["tune"])
            t.to_csv(out / "e3_tuning.csv", index=False)
            print("Đã chọn:", chosen_cfg(cfg, out))
            continue
        if part in ("tune", "check"):
            p = parts["tune"]
            cell = {"alpha": float(p["alpha"]), "variant": p["variant"], "seed": p["seed"]}
            rate = base_rate(run | cell)
            if part == "tune":
                grid_t = [{"max_grad_norm": float(C), "lr": float(lr), "batch_size": int(bs)}
                          for C, lr, bs in product(p["clips"], p["lrs"], p["batches"])]
                eps = p["epsilon"]
            else:
                grid_t = ([{"max_grad_norm": float(C), "lr": float(lr), "batch_size": int(bs)}
                           for C, lr, bs in (c.split(",") for c in a.candidates)]
                          if a.candidates else [chosen_cfg(cfg, out)])
                eps = parts["check"]["epsilon"]
            rows = []
            jobs = [(f"{part} eps={eps:g} C={g['max_grad_norm']:g} lr={g['lr']:g} batch={g['batch_size']}",
                     mode_cfg(run | cell, eps, g, tune_delta), None) for g in grid_t]
            run_jobs(jobs, a.jobs, lambda res: rows.append(tuning_row(res, part, rate)))
            t = load_tuning(out)
            t = t[~t.run_id.isin([r["run_id"] for r in rows])]
            t = pd.concat([t, pd.DataFrame(rows)] if len(t) else [pd.DataFrame(rows)],
                          ignore_index=True)[TUNING_COLUMNS]
            if part == "tune":
                t = select(t, p)
            t.to_csv(out / "e3_tuning.csv", index=False)
            show = t[t.kind == part].drop(columns=["run_id", "variant", "alpha", "seed"])
            with pd.option_context("display.width", 250, "display.precision", 4):
                print(show.sort_values("final_val_auprc", ascending=False).to_string(index=False))
            if part == "tune":
                print("Đã chọn:", chosen_cfg(cfg, out))
            elif any(r["collapsed"] for r in rows):
                raise SystemExit(f"Cấu hình đã chọn SỤP ở epsilon = {eps:g} (seed 99): dừng, "
                                 "chưa chạy lưới chính.")
        elif part == "off":
            ch = chosen_cfg(cfg, out)
            if (ch["lr"], ch["batch_size"]) == (E1_LR, E1_BATCH):
                print("lr và batch đã chọn trùng E1: mốc off dùng FedAvg E1 (mode off của main).")
                continue
            jobs = [(f"off lr={ch['lr']:g} batch={ch['batch_size']} alpha={al:g} {v} seed={sd}",
                     run | {"alpha": float(al), "variant": v, "seed": sd, "lr": ch["lr"],
                            "batch_size": ch["batch_size"]}, ckpt)
                    for al, v, sd in product(parts["off"]["alphas"], grid["variants"], grid["seeds"])]
            run_jobs(jobs, a.jobs, lambda res: save_main(res, out))
        elif part == "main":
            ch = chosen_cfg(cfg, out)
            print("Cấu hình cố định:", ch)
            jobs = [(f"{mode} alpha={al:g} {v} seed={sd}",
                     mode_cfg(run | {"alpha": float(al), "variant": v, "seed": sd}, mode, ch, delta), ckpt)
                    for mode, al, v, sd in product(grid["modes"], grid["alphas"], grid["variants"],
                                                   grid["seeds"])]
            # job DP dài nhất chạy trước, off nhanh nhất chạy sau
            order = {"dp": 0, "clip_only": 1, "off": 2}
            jobs = pending(sorted(jobs, key=lambda j: order[j[1].get("dp_mode", "off")]), out, ckpt, "e3")
            off_rows = []

            def done_main(res):
                save_main(res, out)
                if res["config"]["dp_mode"] == "off":
                    off_rows.append(res["row"])

            run_jobs(jobs, a.jobs, done_main)
            if off_rows and not a.smoke:  # off phải trùng E1
                e1 = pd.read_csv(ROOT / "results" / "e1_runs.csv").set_index("run_id")["auprc"]
                diff = max(abs(r["auprc"] - e1[r["run_id"]]) for r in off_rows if r["run_id"] in e1)
                miss = [r["run_id"] for r in off_rows if r["run_id"] not in e1]
                print(f"off so với E1: {len(off_rows) - len(miss)} lần chạy, lệch tối đa {diff:.1e}")
                if miss or diff > 1e-9:
                    raise SystemExit(f"off không trùng E1 (thiếu {miss}, lệch {diff:.1e})")
        elif part == "sens":
            p = parts["sens"]
            ch = chosen_cfg(cfg, out) | {"max_grad_norm": float(p["max_grad_norm"])}
            print("Độ nhạy (phụ lục), cấu hình:", ch)
            sens_ckpt = ckpt.parent / "e3_sens"
            jobs = [(f"sens C={ch['max_grad_norm']:g} eps={e:g} alpha={al:g} {v} seed={sd}",
                     mode_cfg(run | {"alpha": float(al), "variant": v, "seed": sd}, e, ch, delta), sens_ckpt)
                    for e, al, v, sd in product(p["epsilons"], p["alphas"], grid["variants"], grid["seeds"])]
            run_jobs(pending(jobs, out, sens_ckpt, "e3_sens"), a.jobs,
                     lambda res: save_main(res, out, "e3_sens"))
        else:
            raise SystemExit(f"Phần không hợp lệ: {part}")


if __name__ == "__main__":
    main()
