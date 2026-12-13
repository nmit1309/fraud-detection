"""E1: local-only. Mỗi ngân hàng tự train, đánh giá trên global test (giống central).

Chạy: python src/baseline_local.py --alpha 100 --variant pure --seeds 42 43 44 45 46
"""
import argparse

import pandas as pd

from data import ROOT, load_splits, pool, prepare
from metrics import evaluate
from models import MODELS, train_model


def run(alpha: float, variant: str, seed: int) -> list[dict]:
    splits = load_splits(alpha, variant, seed)
    test = pool(splits, "test")
    rows = []
    for bank, s in splits.items():
        # scaler và ngưỡng đều chỉ dùng dữ liệu của chính ngân hàng đó
        (xtr, ytr), (xv, yv), (xte, yte) = prepare(s["train"], s["val"], test)
        for name in MODELS:
            predict = train_model(name, xtr, ytr, xv, yv, seed)
            res = evaluate(yv, predict(xv), yte, predict(xte))
            rows.append({"setting": "local", "model": name, "alpha": alpha, "variant": variant,
                         "seed": seed, "bank": bank + 1, "n_fraud_train": int(ytr.sum()), **res})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=100)
    ap.add_argument("--variant", choices=["pure", "min20"], default="pure")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    a = ap.parse_args()

    rows = []
    for seed in a.seeds:
        print("Đang chạy seed", seed, flush=True)
        rows += run(a.alpha, a.variant, seed)
    out = pd.DataFrame(rows)
    path = ROOT / "results" / f"e1_local_alpha{a.alpha:g}_{a.variant}.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)

    # trung bình 5 ngân hàng trong mỗi seed, rồi mean/std theo seed
    cols = ["auprc", "roc_auc", "f1"]
    per_seed = out.groupby(["model", "seed"])[cols].mean()
    print(per_seed.groupby("model").agg(["mean", "std"]).round(4))
    print("Đã lưu:", path)
