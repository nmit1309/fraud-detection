"""E3: FedAvg với DP-SGD mức mẫu. Các phần chạy theo thứ tự trong config (mục parts).

    python src/run_e3.py --smoke                                  # configs/e3.yaml (v2)
    python src/run_e3.py --parts tune --jobs 12
    python src/run_e3.py --parts off main --jobs 12
    python src/run_e3.py --config configs/e3_v1.yaml --parts ...  # tái tạo E3 v1

Mọi file mang tiền tố `name` của config (e3_v1, e3_v2): results/{name}_*.csv,
checkpoints/{name}/ (phụ lục độ nhạy: checkpoints/{name}/sens/).

Phần:
  tune   chọn (rounds, C, lr, batch) ở một epsilon, alpha, variant, trên các seed tinh chỉnh
         (tách khỏi seed đánh giá 0–4), theo AUPRC VAL gộp ở vòng cuối, TRUNG BÌNH qua các seed
         tinh chỉnh. sigma tính lại theo số vòng để giữ đúng epsilon. Ghi {name}_tuning.csv
         (kèm tỉ lệ gradient bị cắt theo nhãn ở vòng đầu và vòng cuối) và
         {name}_tuning_history.csv (AUPRC val/test theo vòng).
  select chọn lại từ {name}_tuning.csv có sẵn, không train.
  check  cấu hình đã chọn ở epsilon của parts.check, seed tinh chỉnh đầu tiên; sụp thì DỪNG.
         --candidates 3,0.001,512 ...: thử thêm cấu hình khác (vẫn ghi kind=check).
  off    FedAvg không DP với (rounds, lr, batch) đã chọn, chỉ khi khác E1 (100, 0.001, 512).
  sens   phụ lục độ nhạy: max_grad_norm khác, cùng cấu hình còn lại; {name}_sens_*.csv.
  main   lưới modes x alphas x seeds với cấu hình cố định. Mode off = FedAvg E1 (chạy lại để có
         checkpoint, phải trùng E1 tới 1e-9). Bỏ qua lần chạy đã có trong {name}_runs.csv và có
         checkpoint.

Kết quả: {name}_runs.csv (schema chuẩn), _per_bank, _history (AUPRC theo vòng), _eps_by_round,
_clip; checkpoint vòng cuối (không commit). Mô hình báo cáo luôn là mô hình VÒNG CUỐI.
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
    "kind", "alpha", "variant", "seed", "target_epsilon", "rounds", "max_grad_norm", "lr", "batch_size",
    "delta", "final_val_auprc", "final_test_auprc", "best_val_auprc", "eps_actual_max", "collapsed",
    "clip_frac_fraud_first", "clip_frac_legit_first", "clip_frac_fraud_last",
    "clip_frac_legit_last", "sec_per_round", "selected", "run_id",
]
CFG_KEYS = ("rounds", "max_grad_norm", "lr", "batch_size")


def mode_cfg(run, mode, chosen, delta):
    """Config của một mode. off = FedAvg E1 nguyên vẹn (lr, batch của e1.yaml)."""
    if mode == "off":
        return dict(run)
    base = run | {k: chosen[k] for k in CFG_KEYS if k in chosen}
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


def config_delta(cfg):
    """MỘT delta cho MỌI lần chạy DP (tinh chỉnh, kiểm tra, lưới chính, độ nhạy): dp.delta của config.
    E3 v1 có thêm dp.tune_delta (tinh chỉnh 1e-5, lưới chính 1e-6); khoá này nay bị cấm."""
    if "tune_delta" in cfg["dp"]:
        raise SystemExit("dp.tune_delta không còn được hỗ trợ: mọi lần chạy dùng chung dp.delta")
    if cfg["dp"].get("delta") is None:
        raise SystemExit("dp.delta chưa đặt trong config")
    return float(cfg["dp"]["delta"])


def check_delta(res, delta):
    """Lần chạy DP phải ghi đúng delta của config vào dòng kết quả (cột delta của CSV)."""
    if res["config"]["dp_mode"] == "dp" and res["row"]["delta"] != delta:
        raise SystemExit(f"{res['row']['run_id']}: delta = {res['row']['delta']} khác config ({delta})")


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
            "target_epsilon": c["target_epsilon"], "rounds": c["rounds"],
            "max_grad_norm": c["max_grad_norm"],
            "lr": c["lr"], "batch_size": c["batch_size"], "delta": r["delta"],
            "final_val_auprc": res["history"][-1]["val_auprc"], "final_test_auprc": r["auprc"],
            "best_val_auprc": r["val_auprc"], "eps_actual_max": r["eps_actual_max"],
            "collapsed": r["auprc"] <= 2 * rate,
            "clip_frac_fraud_first": ff, "clip_frac_legit_first": lf,
            "clip_frac_fraud_last": fl, "clip_frac_legit_last": ll,
            "sec_per_round": res["sec_per_round"], "selected": False, "run_id": r["run_id"]}


def select(t, p):
    """Chọn cấu hình (rounds, C, lr, batch) có AUPRC VAL gộp ở vòng cuối, TRUNG BÌNH qua các seed
    tinh chỉnh, cao nhất (hoà thì rounds, C, lr, batch nhỏ hơn). Chỉ xét batch trong
    select_batches (batch <= n_i ở MỌI ô của lưới chính) và cấu hình có đủ mọi seed tinh chỉnh.
    Mọi dòng của cấu hình được chọn có selected = True."""
    ok = t[(t.kind == "tune") & t.batch_size.isin(p.get("select_batches", p["batches"]))]
    g = ok.groupby(list(CFG_KEYS)).agg(val=("final_val_auprc", "mean"), n=("seed", "nunique"))
    g = g[g.n == len(tune_seeds(p))].reset_index()
    best = g.sort_values(["val", *CFG_KEYS], ascending=[False, True, True, True, True]).iloc[0]
    hit = (t.kind == "tune")
    for k in CFG_KEYS:
        hit &= t[k] == best[k]
    return t.assign(selected=hit)


def tune_seeds(p):
    return list(p["seeds"]) if "seeds" in p else [p["seed"]]


def load_tuning(out, name, rounds):
    path = out / f"{name}_tuning.csv"
    if not path.exists():
        return pd.DataFrame(columns=TUNING_COLUMNS)
    t = pd.read_csv(path)
    if "rounds" not in t:  # e3_v1_tuning.csv: mọi lần chạy dùng số vòng của e1.yaml
        t.insert(TUNING_COLUMNS.index("rounds"), "rounds", rounds)
    if "delta" not in t:  # e3_v1_tuning.csv không có cột delta (v1 tinh chỉnh ở 1e-5)
        t.insert(TUNING_COLUMNS.index("delta"), "delta", float("nan"))
    return t


def chosen_cfg(cfg, out):
    c = dict(cfg["chosen"])
    c.setdefault("rounds", None)
    if all(c[k] is not None for k in CFG_KEYS):
        return c
    t = load_tuning(out, cfg["name"], cfg["run"]["rounds"])
    sel = t[(t.kind == "tune") & t.selected.astype(bool)][list(CFG_KEYS)].drop_duplicates()
    if len(sel) != 1:
        raise SystemExit("Chưa có cấu hình được chọn: chạy --parts tune trước")
    s = sel.iloc[0]
    return {"rounds": int(s.rounds), "max_grad_norm": float(s.max_grad_norm), "lr": float(s.lr),
            "batch_size": int(s.batch_size)}


SIDE_FILES = (("per_bank", BANK_COLUMNS), ("history", HISTORY_COLUMNS),
              ("eps_by_round", DP_EPS_COLUMNS), ("clip", CLIP_COLUMNS))


def save_main(res, out, name):
    """Ghi các file phụ TRƯỚC, {name}_runs.csv SAU CÙNG: một dòng trong runs.csv (kèm checkpoint)
    nghĩa là lần chạy đã ghi đủ. Mỗi upsert ghi file tạm rồi os.replace, và thay dòng theo run_id."""
    upsert(out / f"{name}_per_bank.csv", res["per_bank"], BANK_COLUMNS)
    upsert(out / f"{name}_history.csv", res["history"], HISTORY_COLUMNS)
    upsert(out / f"{name}_eps_by_round.csv", res["dp"]["eps_history"], DP_EPS_COLUMNS)
    upsert(out / f"{name}_clip.csv", res["dp"]["clip_history"], CLIP_COLUMNS)
    upsert(out / f"{name}_runs.csv", [res["row"]], RUN_COLUMNS)


def cleanup(out, ckpt, name):
    """Dọn phần dở dang của lần chạy bị ngắt. Lần chạy XONG = có dòng trong {name}_runs.csv VÀ có
    checkpoint. Xoá: file .tmp; dòng runs.csv không có checkpoint; dòng ở file phụ và checkpoint
    của run_id chưa xong. Trả về tập run_id đã xong."""
    for tmp in out.glob(f"{name}_*.tmp"):
        tmp.unlink()
        print("xoá", tmp.name)
    path = out / f"{name}_runs.csv"
    runs = pd.read_csv(path, float_precision="round_trip") if path.exists() else pd.DataFrame(columns=["run_id"])
    has_ckpt = {p.stem for p in ckpt.glob("*.pt")} if ckpt.exists() else set()
    done = set(runs.run_id) & has_ckpt
    if len(runs) != len(done):
        print(f"xoá {len(runs) - len(done)} dòng {path.name} không có checkpoint")
        runs[runs.run_id.isin(done)].to_csv(path, index=False)
    for f, _ in SIDE_FILES:
        fp = out / f"{name}_{f}.csv"
        if fp.exists():
            t = pd.read_csv(fp, float_precision="round_trip")
            keep = t.run_id.isin(done)
            if not keep.all():
                print(f"xoá {int((~keep).sum())} dòng dở dang trong {fp.name}")
                t[keep].to_csv(fp, index=False)
    for rid in has_ckpt - done:
        (ckpt / f"{rid}.pt").unlink()
        print("xoá checkpoint dở dang", rid)
    return done


def pending(jobs, out, ckpt, name):
    """Dọn phần dở dang rồi bỏ các job đã xong (theo run_id), để chạy lại cùng lệnh là chạy tiếp."""
    done = cleanup(out, ckpt, name)
    todo = [j for j in jobs if prepare(j[1])[2] not in done]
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
    grid, run, parts, name = cfg["grid"], cfg["run"], cfg["parts"], cfg["name"]
    delta = config_delta(cfg)
    print(f"delta = {delta:g} cho mọi lần chạy DP")
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    ckpt = ROOT / "checkpoints" / ("smoke" if a.smoke else "") / name
    out.mkdir(parents=True, exist_ok=True)
    idx = global_test_index(load_ulb(), run["split_seed"], run["global_test_frac"])
    print(f"Test toàn cục: {len(idx)} dòng")

    for part in a.parts or list(parts):
        print(f"\n=== {part} ===", flush=True)
        if part == "select":  # chọn lại từ e3_tuning.csv, không train
            t = select(load_tuning(out, name, run["rounds"]), parts["tune"])
            t.to_csv(out / f"{name}_tuning.csv", index=False)
            print("Đã chọn:", chosen_cfg(cfg, out))
            continue
        if part in ("tune", "check"):
            p = parts["tune"]
            cell = {"alpha": float(p["alpha"]), "variant": p["variant"]}
            rate = base_rate(run | cell | {"seed": tune_seeds(p)[0]})
            if part == "tune":
                grid_t = [({"rounds": int(r), "max_grad_norm": float(C), "lr": float(lr),
                            "batch_size": int(bs)}, sd)
                          for r, C, lr, bs, sd in product(p.get("rounds", [run["rounds"]]), p["clips"],
                                                          p["lrs"], p["batches"], tune_seeds(p))]
                eps = p["epsilon"]
            else:
                cands = ([{"max_grad_norm": float(C), "lr": float(lr), "batch_size": int(bs)}
                          for C, lr, bs in (c.split(",") for c in a.candidates)]
                         if a.candidates else [chosen_cfg(cfg, out)])
                grid_t = [(g, tune_seeds(p)[0]) for g in cands]
                eps = parts["check"]["epsilon"]
            rows = []
            jobs = [(f"{part} eps={eps:g} rounds={g.get('rounds', run['rounds'])} C={g['max_grad_norm']:g} "
                     f"lr={g['lr']:g} batch={g['batch_size']} seed={sd}",
                     mode_cfg(run | cell | {"seed": sd}, eps, g, delta), None) for g, sd in grid_t]
            jobs.sort(key=lambda j: -j[1]["rounds"])  # job dài chạy trước

            def done_tune(res):
                rows.append(tuning_row(res, part, rate))
                upsert(out / f"{name}_tuning_history.csv", res["history"], HISTORY_COLUMNS)

            run_jobs(jobs, a.jobs, lambda res: (check_delta(res, delta), done_tune(res)))
            t = load_tuning(out, name, run["rounds"])
            t = t[~t.run_id.isin([r["run_id"] for r in rows])]
            t = pd.concat([t, pd.DataFrame(rows)] if len(t) else [pd.DataFrame(rows)],
                          ignore_index=True)[TUNING_COLUMNS]
            if part == "tune":
                t = select(t, p)
            t.to_csv(out / f"{name}_tuning.csv", index=False)
            show = t[t.kind == part].drop(columns=["run_id", "variant", "alpha", "seed"])
            with pd.option_context("display.width", 250, "display.precision", 4):
                print(show.sort_values("final_val_auprc", ascending=False).to_string(index=False))
            if part == "tune":
                m = (t[t.kind == "tune"].groupby(list(CFG_KEYS)).final_val_auprc
                     .agg(["mean", "std", "count"]).sort_values("mean", ascending=False))
                with pd.option_context("display.width", 250, "display.precision", 4):
                    print("\nVal gộp vòng cuối, trung bình qua seed tinh chỉnh:\n" + m.to_string())
                print("Đã chọn:", chosen_cfg(cfg, out))
            elif any(r["collapsed"] for r in rows):
                raise SystemExit(f"Cấu hình đã chọn SỤP ở epsilon = {eps:g}: dừng, "
                                 "chưa chạy lưới chính.")
        elif part == "off":
            ch = chosen_cfg(cfg, out)
            if all(ch[k] == run[k] for k in ("rounds", "lr", "batch_size")):  # run = e1.yaml
                print("rounds, lr, batch đã chọn trùng E1: mốc off dùng FedAvg E1 (mode off của main).")
                continue
            jobs = [(f"off rounds={ch['rounds']} lr={ch['lr']:g} batch={ch['batch_size']} alpha={al:g} {v} seed={sd}",
                     run | {"alpha": float(al), "variant": v, "seed": sd, "rounds": ch["rounds"],
                            "lr": ch["lr"], "batch_size": ch["batch_size"]}, ckpt)
                    for al, v, sd in product(parts["off"]["alphas"], grid["variants"], grid["seeds"])]
            run_jobs(pending(jobs, out, ckpt, name), a.jobs,
                     lambda res: (check_delta(res, delta), save_main(res, out, name)))
        elif part == "main":
            ch = chosen_cfg(cfg, out)
            print("Cấu hình cố định:", ch)
            jobs = [(f"{mode} alpha={al:g} {v} seed={sd}",
                     mode_cfg(run | {"alpha": float(al), "variant": v, "seed": sd}, mode, ch, delta), ckpt)
                    for mode, al, v, sd in product(grid["modes"], grid["alphas"], grid["variants"],
                                                   grid["seeds"])]
            # job DP dài nhất chạy trước, off nhanh nhất chạy sau
            order = {"dp": 0, "clip_only": 1, "off": 2}
            jobs = pending(sorted(jobs, key=lambda j: order[j[1].get("dp_mode", "off")]), out, ckpt, name)
            run_jobs(jobs, a.jobs, lambda res: (check_delta(res, delta), save_main(res, out, name)))
            if not a.smoke:  # mọi mốc off E1 trong runs.csv (kể cả từ lần chạy trước) phải trùng E1
                r = pd.read_csv(out / f"{name}_runs.csv")
                off = r[(r.dp == False) & r.max_grad_norm.isna()  # noqa: E712
                        & (r.rounds == run["rounds"]) & (r.lr == run["lr"]) & (r.batch_size == run["batch_size"])]
                e1 = pd.read_csv(ROOT / "results" / "e1_runs.csv").set_index("run_id")["auprc"]
                miss = sorted(set(off.run_id) - set(e1.index))
                diff = max((abs(x - e1[i]) for i, x in zip(off.run_id, off.auprc) if i in e1), default=0.0)
                print(f"off so với E1: {len(off) - len(miss)} lần chạy, lệch tối đa {diff:.1e}")
                if miss or diff > 1e-9:
                    raise SystemExit(f"off không trùng E1 (thiếu {miss}, lệch {diff:.1e})")
        elif part == "sens":
            p = parts["sens"]
            ch = chosen_cfg(cfg, out) | {"max_grad_norm": float(p["max_grad_norm"])}
            print("Độ nhạy (phụ lục), cấu hình:", ch)
            sens_ckpt = ckpt / "sens"
            jobs = [(f"sens C={ch['max_grad_norm']:g} eps={e:g} alpha={al:g} {v} seed={sd}",
                     mode_cfg(run | {"alpha": float(al), "variant": v, "seed": sd}, e, ch, delta), sens_ckpt)
                    for e, al, v, sd in product(p["epsilons"], p["alphas"], grid["variants"], grid["seeds"])]
            run_jobs(pending(jobs, out, sens_ckpt, f"{name}_sens"), a.jobs,
                     lambda res: (check_delta(res, delta), save_main(res, out, f"{name}_sens")))
        else:
            raise SystemExit(f"Phần không hợp lệ: {part}")


if __name__ == "__main__":
    main()
