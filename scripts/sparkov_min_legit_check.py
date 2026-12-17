"""Chọn min_legit cho Sparkov (quy tắc định trước, chỉ dựa trên kích thước phân vùng, không nhìn kết quả).

    $env:PYTHONIOENCODING = "utf-8"
    python scripts/sparkov_min_legit_check.py

Với min_legit ∈ {0, 1000, 5000}, mọi variant (min20, pure), alpha {100, 1, 0.1}, seed 0-4:
  - tỉ lệ gian lận LỚN NHẤT của một ngân hàng (trong train);
  - số giao dịch hợp lệ NHỎ NHẤT của một ngân hàng (train + val + test);
  - % giao dịch hợp lệ bị giữ sẵn = 5 * min_legit / số hợp lệ ngoài test toàn cục.
Quy tắc: giá trị nhỏ nhất trong {1000, 5000} sao cho mọi ngân hàng (alpha = 0.1, seed 0-4, cả hai
variant) có tỉ lệ gian lận trong train <= 20 %. Ghi results/sparkov_min_legit_check.csv.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import load_config  # noqa: E402
from data import LABEL, ROOT, load_dataset, load_splits, resolve_test_index  # noqa: E402

CANDIDATES = (1000, 5000)
MAX_RATE = 0.20


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    run = load_config(ROOT / "configs" / "e1.yaml")["run"] | {"dataset": "sparkov"}
    df = load_dataset(run)
    n_legit_pool = int((df.drop(index=resolve_test_index(run))[LABEL] == 0).sum())
    rows = []
    for m in (0, *CANDIDATES):
        for variant in ("min20", "pure"):
            for alpha in (100.0, 1.0, 0.1):
                for seed in range(5):
                    splits, _ = load_splits(run | {"alpha": alpha, "variant": variant, "seed": seed,
                                                   "min_legit": m})
                    for b, s in splits.items():
                        tr = s["train"][LABEL]
                        n_all = sum(len(d) for d in s.values())
                        f_all = sum(int(d[LABEL].sum()) for d in s.values())
                        rows.append({"min_legit": m, "variant": variant, "alpha": alpha,
                                     "seed": seed, "bank_id": b, "n": n_all, "n_fraud": f_all,
                                     "n_legit": n_all - f_all, "n_train": len(tr),
                                     "fraud_rate_train": tr.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results" / "sparkov_min_legit_check.csv", index=False)
    s = (t.groupby(["min_legit", "variant", "alpha"])
         .agg(max_fraud_rate_train=("fraud_rate_train", "max"), min_n_legit=("n_legit", "min"),
              min_n=("n", "min"), max_n=("n", "max")).reset_index())
    s["pct_legit_reserved"] = 100 * 5 * s.min_legit / n_legit_pool
    print(f"Giao dịch hợp lệ ngoài test toàn cục: {n_legit_pool}")
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ok = [m for m in CANDIDATES
          if t[(t.min_legit == m) & (t.alpha == 0.1)].fraud_rate_train.max() <= MAX_RATE]
    print(f"\nĐạt quy tắc (tỉ lệ gian lận train <= {MAX_RATE:.0%} ở alpha = 0.1): {ok}")
    print("Chốt min_legit =", min(ok) if ok else "KHÔNG CÓ (dừng, báo lại)")

    # alpha = 1 và 100: so với min_legit = 0, cùng (variant, alpha, seed, bank)
    key = ["variant", "alpha", "seed", "bank_id"]
    base = t[t.min_legit == 0].set_index(key)
    for m in CANDIDATES:
        cur = t[t.min_legit == m].set_index(key)
        d = (cur[["n", "n_fraud"]] - base[["n", "n_fraud"]]).abs()
        d["rel_n"] = d.n / base.n
        print(f"\nmin_legit = {m} so với 0 (|chênh| lớn nhất theo ngân hàng):")
        print(d.groupby(level=["variant", "alpha"]).max().to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
