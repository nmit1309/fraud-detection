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


def collapse_cell(runs: pd.DataFrame, per_bank: pd.DataFrame) -> pd.DataFrame:
    """FedAvg, alpha=0,1, pure: từng seed, vì mean ± std che mất việc có seed sụp hẳn.

    Tỉ lệ dữ liệu train của các ngân hàng có gian lận = tổng trọng số FedAvg của họ. Cột ge20
    chỉ tính ngân hàng có >= 20 ca, vì một ngân hàng lớn chỉ có 1-2 ca cũng làm cột đầu rất cao.
    """
    cell = runs[(runs.setting == "fedavg") & (runs.variant == "pure") & (runs.alpha == 0.1)]
    rows = []
    for r in cell.sort_values("seed").itertuples():
        b = per_bank[per_bank.run_id == r.run_id]
        has, ge20 = b[b.n_fraud_train > 0], b[b.n_fraud_train >= 20]
        rows.append({"seed": r.seed, "auprc": r.auprc, "roc_auc": r.roc_auc,
                     "n_banks_with_fraud": len(has), "n_fraud_train": int(b.n_fraud_train.sum()),
                     "train_share_fraud_banks_%": 100 * has.n_train.sum() / b.n_train.sum(),
                     "train_share_ge20_fraud_%": 100 * ge20.n_train.sum() / b.n_train.sum(),
                     "banks_fraud/n_train": "; ".join(
                         f"{x.bank_id}: {x.n_fraud_train}/{x.n_train}" for x in has.itertuples())})
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = ROOT / "results"
    runs = pd.read_csv(res / "e1_runs.csv")
    table = fmt(summary(runs)).sort_index(level=["variant", "alpha"], ascending=[True, False])
    table.to_csv(res / "e1_summary.csv", encoding="utf-8-sig")
    print(table.to_string())

    seeds = collapse_cell(runs, pd.read_csv(res / "e1_per_bank.csv"))
    seeds.to_csv(res / "e1_fedavg_alpha0.1_pure_by_seed.csv", index=False)
    print("\nFedAvg, alpha=0.1, pure, từng seed\n" + seeds.round(4).to_string(index=False))

    old = pd.concat([pd.read_csv(p) for p in sorted((res / "legacy").glob("e1_*.csv"))])
    parts = {"cũ (test đổi theo seed, 42-46)": old, "mới": runs}
    if (res / "e1_prepcheck_runs.csv").exists():
        parts["mới + chuẩn hoá cũ"] = pd.read_csv(res / "e1_prepcheck_runs.csv")
    cmp = pd.concat({k: fmt(summary(d[d.alpha == 100]), ["auprc"])["auprc"]
                     for k, d in parts.items()}, axis=1)
    print("\nAUPRC, alpha=100\n" + cmp.to_string())

    # MLP tập trung: bản dừng sớm (cũ) so với đủ 100 epoch, lấy epoch cuối (mới)
    stop = pd.read_csv(res / "legacy" / "central_mlp_earlystop_e1_runs.csv")
    mlp = runs[(runs.setting == "central") & (runs.model == "mlp")]
    ms = ["auprc", "roc_auc", "f1"]
    both = pd.concat({"dừng sớm (cũ)": fmt(summary(stop), ms)[ms],
                      "100 epoch (mới)": fmt(summary(mlp), ms)[ms]}, axis=1)
    print("\nMLP tập trung\n" + both.droplevel(["setting", "model"]).to_string())


if __name__ == "__main__":
    main()
