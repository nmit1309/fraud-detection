"""Bước 0 của dataset 2 (Sparkov): mẫu con, đặc trưng, test toàn cục, phân vùng, thống kê.

    $env:PYTHONIOENCODING = "utf-8"
    python scripts/prepare_sparkov.py

Tạo (hoặc kiểm tra nếu đã có, không ghi đè): data/sparkov/subsample_idx.npy,
global_test_idx.npy, global_test_idx_card.npy (phân vùng dùng min_legit trong
configs/e1_sparkov.yaml); cache đặc trưng data/sparkov/features_v1.parquet.
Lưu phân vùng seed 0 vào data/partitions/sparkov/alpha_{a}[_min20]/bank_{i}/*.parquet (để xem;
mã thí nghiệm tính lại bằng data.load_splits, như ULB). Thống kê:
  results/sparkov_data_stats.csv       dữ liệu gốc, mẫu con, hai bản test
  results/sparkov_partition_stats.csv  mọi (variant, alpha, seed 0-4, ngân hàng, tập)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sparkov  # noqa: E402
from config import load_config  # noqa: E402
from data import LABEL, ROOT, load_splits, resolve_test_index  # noqa: E402
from partition import save_splits  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw = sparkov.load_raw()
    t = pd.to_datetime(raw["trans_date_trans_time"])
    rows = [{"set": "raw_merged", "n": len(raw), "n_fraud": int(raw[LABEL].sum()),
             "n_cards": raw.cc_num.nunique(),
             "n_cards_with_fraud": raw.loc[raw[LABEL] == 1, "cc_num"].nunique(),
             "t_min": t.min(), "t_max": t.max()}]
    n_in = sum(len(pd.read_csv(sparkov.RAW_DIR / f, usecols=["trans_num"]))
               for f in sparkov.RAW_FILES)
    print(f"Gốc: {n_in} dòng trước khi bỏ trùng trans_num, {len(raw)} sau")

    df, groups = sparkov.load_sparkov(), sparkov.card_groups()
    ts = t.loc[df.index]
    rows.append({"set": "subsample", "n": len(df), "n_fraud": int(df[LABEL].sum()),
                 "n_cards": groups.nunique(),
                 "n_cards_with_fraud": groups[df[LABEL] == 1].nunique(),
                 "t_min": ts.min(), "t_max": ts.max()})
    run = load_config(ROOT / "configs" / "e1_sparkov.yaml")["run"]  # dataset, min_legit
    assert run["dataset"] == "sparkov"
    for how in ("random", "card"):
        idx = resolve_test_index(run | {"global_test": how})
        rest = df.index.difference(idx)
        test_cards, train_cards = set(groups.loc[idx]), set(groups.loc[rest])
        rows.append({"set": f"test_{how}", "n": len(idx), "n_fraud": int(df.loc[idx, LABEL].sum()),
                     "n_cards": len(test_cards),
                     "n_cards_with_fraud": groups.loc[idx][df.loc[idx, LABEL] == 1].nunique(),
                     "n_cards_also_in_rest": len(test_cards & train_cards),
                     "t_min": ts.loc[idx].min(), "t_max": ts.loc[idx].max()})
    stats = pd.DataFrame(rows)
    stats["fraud_rate"] = stats.n_fraud / stats.n
    stats.to_csv(ROOT / "results" / "sparkov_data_stats.csv", index=False)
    print(stats.to_string(index=False))

    out, prow = ROOT / "data" / "partitions" / "sparkov", []
    for variant in ("min20", "pure"):
        for alpha in (100.0, 1.0, 0.1):
            for seed in range(5):
                splits, _ = load_splits(run | {"alpha": alpha, "variant": variant, "seed": seed})
                if seed == 0:
                    sub = f"alpha_{alpha:g}" + ("_min20" if variant == "min20" else "")
                    save_splits(splits, out / sub)
                for b, sets in splits.items():
                    for name, d in sets.items():
                        prow.append({"variant": variant, "alpha": alpha, "seed": seed, "bank_id": b,
                                     "split": name, "n": len(d), "n_fraud": int(d[LABEL].sum())})
    p = pd.DataFrame(prow)
    p.to_csv(ROOT / "results" / "sparkov_partition_stats.csv", index=False)
    tot = (p.groupby(["variant", "alpha", "seed", "bank_id"])[["n", "n_fraud"]].sum()
           .reset_index())
    tr = p[p.split == "train"].groupby(["variant", "alpha", "seed", "bank_id"]).n_fraud.sum()
    tot["n_fraud_train"] = tr.values
    te = p[p.split == "test"].groupby(["variant", "alpha", "seed", "bank_id"]).n_fraud.sum()
    tot["n_fraud_test"] = te.values
    print("\nSeed 0, mỗi ngân hàng (train+val+test):")
    s0 = tot[tot.seed == 0].pivot_table(index=["variant", "alpha"], columns="bank_id",
                                        values=["n", "n_fraud"])
    print(s0.to_string())
    print("\nKhoảng qua seed 0-4 (min/max theo ngân hàng):")
    print(tot.groupby(["variant", "alpha"]).agg(
        n_min=("n", "min"), n_max=("n", "max"), fraud_min=("n_fraud", "min"),
        fraud_max=("n_fraud", "max"), fraud_test_min=("n_fraud_test", "min")).to_string())


if __name__ == "__main__":
    main()
