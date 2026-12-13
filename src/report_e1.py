"""Bảng mean ± std của E1 và so sánh với số cũ. Chạy: python src/report_e1.py"""
import sys

import pandas as pd

from data import ROOT

METRICS = ["auprc", "roc_auc", "f1", "precision", "recall"]
KEYS = ["alpha", "variant", "setting", "model"]


def summary(df: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Local-only: trung bình các ngân hàng trong mỗi seed trước, rồi mới mean/std theo seed."""
    per_seed = df.groupby(KEYS + ["seed"])[metrics].mean()
    return per_seed.groupby(KEYS).agg(["mean", "std", "count"])


def fmt(s: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    return pd.DataFrame({m: s[m].apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
                         for m in metrics}).assign(n_seed=s[metrics[0]]["count"].astype(int))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = ROOT / "results"
    runs = pd.read_csv(res / "e1_runs.csv")
    table = fmt(summary(runs)).sort_index(level=["variant", "alpha"], ascending=[True, False])
    table.to_csv(res / "e1_summary.csv", encoding="utf-8-sig")
    print(table.to_string())

    old = pd.concat([pd.read_csv(p) for p in sorted((res / "legacy").glob("e1_*.csv"))])
    parts = {"cũ (test đổi theo seed, 42-46)": old, "mới": runs}
    if (res / "e1_prepcheck_runs.csv").exists():
        parts["mới + chuẩn hoá cũ"] = pd.read_csv(res / "e1_prepcheck_runs.csv")
    cmp = pd.concat({k: fmt(summary(d[d.alpha == 100]), ["auprc"])["auprc"]
                     for k, d in parts.items()}, axis=1)
    print("\nAUPRC, alpha=100\n" + cmp.to_string())


if __name__ == "__main__":
    main()
