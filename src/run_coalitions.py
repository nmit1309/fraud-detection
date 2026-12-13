"""Train đủ 31 liên minh bằng FedAvg, lưu val_auprc, rồi tính Shapley.

Chạy từ gốc repo: python src/run_coalitions.py --alpha 100 --variant pure --seeds 42
Bị ngắt giữa chừng thì chạy lại, liên minh đã xong được bỏ qua.
"""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from fed import train_federated
from shapley import shapley

BANKS = [0, 1, 2, 3, 4]
OUT = Path(__file__).resolve().parents[1] / "results"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=100)
    ap.add_argument("--variant", choices=["pure", "min20"], default="pure")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--rounds", type=int, default=100)
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    tag = f"alpha{a.alpha:g}_{a.variant}_r{a.rounds}"
    path = OUT / f"coalitions_{tag}.csv"
    rows = pd.read_csv(path, dtype={"banks": str}).to_dict("records") if path.exists() else []
    done = {(r["seed"], r["banks"]): r["val_auprc"] for r in rows}

    def run(banks, seed):
        return train_federated(banks, a.alpha, a.variant, seed,
                               rounds=a.rounds, engine="loop")["val_auprc"]

    table = []
    for seed in a.seeds:
        for k in range(1, len(BANKS) + 1):
            for S in combinations(BANKS, k):
                key = (seed, "|".join(map(str, S)))
                if key not in done:
                    done[key] = run(list(S), seed)
                    rows.append({"seed": seed, "banks": key[1], "val_auprc": done[key]})
                    pd.DataFrame(rows).to_csv(path, index=False)   # lưu ngay
                    print(f"seed {seed} banks {key[1]}: {done[key]:.4f}", flush=True)

        empty = run([], seed)   # không train, AUPRC = tỉ lệ gian lận

        def v(S):
            return done[(seed, "|".join(map(str, sorted(S))))] if S else empty

        phi = shapley(BANKS, v)
        table += [{"seed": seed, "bank": b, "shapley": x} for b, x in phi.items()]

    df = pd.DataFrame(table)
    df.to_csv(OUT / f"shapley_{tag}.csv", index=False)
    print(df.groupby("bank")["shapley"].agg(["mean", "std"]).round(4))

if __name__ == "__main__":
    main()
