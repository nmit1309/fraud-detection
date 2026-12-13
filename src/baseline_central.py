"""E1: baseline tập trung (gộp train của 5 ngân hàng).

Chạy: python src/baseline_central.py --alpha 100 --variant pure --seeds 42
"""
import argparse

import pandas as pd

from data import ROOT, load_splits, pool, prepare
from metrics import evaluate
from models import MODELS, train_model


def run(alpha: float, variant: str, seed: int) -> list[dict]:
    splits = load_splits(alpha, variant, seed)
    (xtr, ytr), (xv, yv), (xte, yte) = prepare(*(pool(splits, n) for n in ("train", "val", "test")))
    rows = []
    for name in MODELS:
        predict = train_model(name, xtr, ytr, xv, yv, seed)
        res = evaluate(yv, predict(xv), yte, predict(xte))
        rows.append({"setting": "central", "model": name, "alpha": alpha,
                     "variant": variant, "seed": seed, **res})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=100)
    ap.add_argument("--variant", choices=["pure", "min20"], default="pure")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    a = ap.parse_args()

    out = pd.DataFrame([r for s in a.seeds for r in run(a.alpha, a.variant, s)])
    path = ROOT / "results" / f"e1_central_alpha{a.alpha:g}_{a.variant}.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    print(out.round(4).to_string(index=False))
    if len(a.seeds) > 1:
        print(out.groupby("model")[["auprc", "roc_auc", "f1"]].agg(["mean", "std"]).round(4))
    print("Đã lưu:", path)
