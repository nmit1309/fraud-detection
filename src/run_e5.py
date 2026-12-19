"""E5: giá trị mọi liên minh bằng FedAvg, Shapley chính xác và 3 quy tắc chia thưởng.

    python src/run_e5.py --smoke                    # 2 vòng, 1 seed, ghi vào results/smoke/
    python src/run_e5.py --jobs 5                   # chạy thật
    python src/run_e5.py --parts shapley rules      # tính lại từ CSV, không train lại

Phần:
  coalitions  train 32 liên minh x seed x alpha, ghi e5_coalitions.csv và e5_bank_info.csv.
              Bị ngắt thì chạy lại, liên minh đã xong được bỏ qua.
  shapley     Shapley chính xác theo từng (alpha, variant, seed), ghi e5_shapley.csv
  rules       chia đều / theo kích thước / Shapley, Gini và tương quan hạng,
              ghi e5_rules.csv và e5_summary.csv

v(S) = AUPRC trên test toàn cục ở vòng cuối (final_round_auprc), theo docs/HANDOFF_HUNG.md.
Không dùng val_auprc (đó là vòng tốt nhất trên val) và không dùng AUPRC theo ngân hàng.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations, product

import numpy as np
import pandas as pd

from config import load_config
from data import ROOT, check_output_name, describe_test
from fed import run_federated
from records import replace_retry
from shapley import shapley

COAL_COLS = ["run_id", "alpha", "variant", "seed", "banks", "final_round_auprc", "val_auprc"]
INFO_COLS = ["run_id", "alpha", "variant", "seed", "bank_id", "n_train", "n_fraud_train"]
KEY = ["alpha", "variant", "seed"]


def save(path, rows, columns):
    """Thêm/thay dòng theo run_id. Đọc mọi cột dạng chuỗi để cột `banks` ("0", "0|1") không bị
    pandas đổi thành số (records.upsert sẽ làm "0" thành "0.0")."""
    if not rows:
        return
    new = pd.DataFrame(rows).reindex(columns=columns).astype(str)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        new = pd.concat([old[~old.run_id.isin(new.run_id)], new], ignore_index=True)
    tmp = path.with_suffix(".tmp")
    new.to_csv(tmp, index=False)
    replace_retry(tmp, path)


def job(cfg):
    """Một liên minh. Chạy trong tiến trình con."""
    res = run_federated(cfg)
    row, banks = res["row"], cfg["client_ids"]
    out = {"coal": {"run_id": row["run_id"], "alpha": cfg["alpha"], "variant": cfg["variant"],
                    "seed": cfg["seed"], "banks": "|".join(map(str, banks)),
                    "final_round_auprc": row["final_round_auprc"], "val_auprc": row["val_auprc"]},
           "info": []}
    if len(banks) == cfg["n_banks"]:   # kích thước từng ngân hàng, lấy từ lần chạy đủ liên minh
        out["info"] = [{"run_id": row["run_id"], "alpha": cfg["alpha"], "variant": cfg["variant"],
                        "seed": cfg["seed"], "bank_id": int(b["bank_id"]),
                        "n_train": int(b["n_train"]), "n_fraud_train": int(b["n_fraud_train"])}
                       for b in res["per_bank"]]
    return out


def run_coalitions(run, grid, out, jobs):
    n = run["n_banks"]
    subsets = [c for k in range(n + 1) for c in combinations(range(n), k)]   # gồm tập rỗng
    path = out / "e5_coalitions.csv"
    done = set()
    if path.exists():
        old = pd.read_csv(path, usecols=KEY + ["banks"], dtype={"banks": str}, keep_default_na=False)
        done = {(float(r.alpha), r.variant, int(r.seed), r.banks) for r in old.itertuples()}
    todo = [{**run, "alpha": float(al), "variant": v, "seed": sd, "client_ids": list(s),
             "n_bootstrap": 1}   # bỏ phần CI theo ngân hàng, Shapley không cần
            for al, v, sd, s in product(grid["alphas"], grid["variants"], grid["seeds"], subsets)
            if (float(al), v, sd, "|".join(map(str, s))) not in done]
    print(f"{len(todo)} lần chạy cần làm, {len(done)} đã xong", flush=True)
    if not todo:
        return
    print(describe_test(run))   # tạo/kiểm tra test toàn cục TRƯỚC khi mở tiến trình con
    t0 = time.time()
    ex = ProcessPoolExecutor(jobs)
    try:
        futs = [ex.submit(job, c) for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            save(path, [r["coal"]], COAL_COLS)
            save(out / "e5_bank_info.csv", r["info"], INFO_COLS)
            c = r["coal"]
            left = (time.time() - t0) / i * (len(todo) - i)
            print(f"[{i}/{len(todo)}] alpha={c['alpha']:g} seed={c['seed']} banks={c['banks'] or '(rỗng)'}"
                  f": {c['final_round_auprc']:.4f}  còn khoảng {left / 60:.0f} phút", flush=True)
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown()


def compute_shapley(n, out):
    c = pd.read_csv(out / "e5_coalitions.csv", dtype={"banks": str}, keep_default_na=False)
    c["final_round_auprc"] = pd.to_numeric(c["final_round_auprc"])
    need = {frozenset(s) for k in range(n + 1) for s in combinations(range(n), k)}
    rows = []
    for (al, v, sd), g in c.groupby(KEY):
        val = {frozenset(int(x) for x in b.split("|")) if b else frozenset(): x
               for b, x in zip(g.banks, g.final_round_auprc)}
        if need - set(val):
            print(f"Bỏ qua alpha={al:g} {v} seed={sd}: thiếu {len(need - set(val))} liên minh")
            continue
        phi = shapley(list(range(n)), lambda S: val[frozenset(S)])
        full, empty = val[frozenset(range(n))], val[frozenset()]
        assert abs(sum(phi.values()) - (full - empty)) < 1e-9, "Shapley không cộng đủ v(N) - v(rỗng)"
        rows += [{"alpha": al, "variant": v, "seed": sd, "bank_id": b, "shapley": x,
                  "v_all": full, "v_empty": empty} for b, x in phi.items()]
    df = pd.DataFrame(rows)
    df.to_csv(out / "e5_shapley.csv", index=False)
    print(f"Đã ghi e5_shapley.csv ({len(df) // n} ô)")


def gini(x):
    x = np.asarray(x, float)
    return float(np.abs(x[:, None] - x[None, :]).sum() / (2 * len(x) * x.sum()))


def compute_rules(out):
    s = pd.read_csv(out / "e5_shapley.csv")
    info = pd.read_csv(out / "e5_bank_info.csv").drop(columns="run_id")
    d = s.merge(info, on=KEY + ["bank_id"], how="inner")
    total = d.v_all - d.v_empty
    d["equal"] = total / d.groupby(KEY).bank_id.transform("count")
    d["by_size"] = total * d.n_train / d.groupby(KEY).n_train.transform("sum")
    d.to_csv(out / "e5_rules.csv", index=False)

    rows = []
    for (al, v), g in d.groupby(["alpha", "variant"]):
        cells = [x for _, x in g.groupby("seed")]
        m = lambda f: float(np.mean([f(x) for x in cells]))
        rows.append({"alpha": al, "variant": v, "n_seeds": len(cells),
                     "gini_equal": 0.0,
                     "gini_size": m(lambda x: gini(x.by_size)),
                     "gini_shapley": m(lambda x: gini(x.shapley)),
                     "spread_shapley": m(lambda x: x.shapley.max() - x.shapley.min()),
                     "rho_shapley_fraud": m(lambda x: x.shapley.rank().corr(x.n_fraud_train.rank())),
                     "rho_shapley_size": m(lambda x: x.shapley.rank().corr(x.n_train.rank())),
                     "min_shapley": float(g.shapley.min())})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "e5_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "e5.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--parts", nargs="+", choices=["coalitions", "shapley", "rules"],
                    default=["coalitions", "shapley", "rules"])
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()

    cfg = load_config(a.config, a.smoke)
    grid, run = cfg["grid"], cfg["run"]
    if a.seeds:
        grid["seeds"] = a.seeds
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    check_output_name(run, "e5")

    if "coalitions" in a.parts:
        run_coalitions(run, grid, out, a.jobs)
    if "shapley" in a.parts:
        compute_shapley(run["n_banks"], out)
    if "rules" in a.parts:
        compute_rules(out)


if __name__ == "__main__":
    main()
