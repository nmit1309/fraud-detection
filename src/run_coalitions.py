"""Train mọi liên minh bằng run_federated, lưu val_auprc, rồi tính Shapley.

Chạy từ gốc repo: python src/run_coalitions.py --seeds 42
Bị ngắt giữa chừng thì chạy lại, liên minh đã xong được bỏ qua.
"""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import pandas as pd
import yaml

from fed import run_federated
from shapley import shapley

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=100)
    ap.add_argument("--variant", default="pure")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--rounds", type=int, help="bỏ trống = theo configs/e1.yaml")
    a = ap.parse_args()

    text = (ROOT / "configs" / "e1.yaml").read_text(encoding="utf-8")
    base = yaml.safe_load(text)["run"] | {"alpha": a.alpha, "variant": a.variant, "engine": "loop"}
    if a.rounds is not None:
        base["rounds"] = a.rounds
    banks_all = range(base["n_banks"])

    # cấu hình đổi thì tên file đổi, không dùng nhầm kết quả cũ
    skip = {"seed", "client_ids"}
    key_cfg = {k: v for k, v in base.items() if k not in skip}
    digest = hashlib.md5(json.dumps(key_cfg, sort_keys=True, default=str).encode()).hexdigest()[:6]
    tag = f"alpha{a.alpha:g}_{a.variant}_r{base['rounds']}_{digest}"
    OUT.mkdir(exist_ok=True)
    path = OUT / f"coalitions_{tag}.csv"
    bank_path = OUT / f"coalitions_perbank_test_{tag}.csv"

    def read(p):
        return pd.read_csv(p, dtype={"banks": str}).to_dict("records") if p.exists() else []

    rows, bank_rows = read(path), read(bank_path)
    done = {(r["seed"], r["banks"]): r["val_auprc"] for r in rows}

    def run(ids, seed):
        return run_federated(base | {"seed": seed, "client_ids": ids})

    table = []
    for seed in a.seeds:
        for k in range(1, len(banks_all) + 1):
            for S in combinations(banks_all, k):
                key = (seed, "|".join(map(str, S)))
                if key in done:
                    continue
                res = run(list(S), seed)
                done[key] = res["row"]["val_auprc"]
                # điểm TEST từng ngân hàng, chỉ để đánh giá sau, không dùng cho Shapley
                bank_rows = [r for r in bank_rows if (r["seed"], r["banks"]) != key]
                bank_rows += [r | {"seed": seed, "banks": key[1]} for r in res["per_bank"]]
                pd.DataFrame(bank_rows).to_csv(bank_path, index=False)
                rows.append({"seed": seed, "banks": key[1], "val_auprc": done[key],
                             "final_val_auprc": res["history"][-1]["val_auprc"]})
                pd.DataFrame(rows).to_csv(path, index=False)   # lưu ngay
                print(f"seed {seed} banks {key[1]}: {done[key]:.4f}", flush=True)

        empty = run([], seed)["row"]["val_auprc"]

        def v(S):
            return done[(seed, "|".join(map(str, sorted(S))))] if S else empty

        phi = shapley(list(banks_all), v)
        table += [{"seed": seed, "bank": b, "shapley": x} for b, x in phi.items()]

    df = pd.DataFrame(table)
    df.to_csv(OUT / f"shapley_{tag}.csv", index=False)
    print(df.groupby("bank")["shapley"].agg(["mean", "std"]).round(4))
    print("Đã lưu:", path)

if __name__ == "__main__":
    main()
