"""Bảng mean ± std của E1 và so sánh với số cũ. Chạy: python src/report_e1.py

MLP tập trung: bản chính là bản DỪNG SỚM (results/legacy/central_mlp_earlystop_e1_runs.csv);
bản đủ 100 epoch, lấy epoch cuối (dòng central/mlp trong e1_runs.csv) chỉ vào phụ lục.
MLP local: bản chính là bản 100 EPOCH CỐ ĐỊNH, lấy epoch cuối (results/e1_local_ep100_runs.csv, từ
23/12/2026); bản dừng sớm (dòng local/mlp trong e1_runs.csv) và bản 300 epoch vào phụ lục
(results/e1_local_mlp_versions.csv). Xem src/local_baseline.py.
"""
import sys

import pandas as pd

import local_baseline as lb
from data import ROOT

METRICS = ["auprc", "roc_auc", "f1", "precision", "recall"]
KEYS = ["alpha", "variant", "setting", "model"]
RES = ROOT / "results"
EARLYSTOP = RES / "legacy" / "central_mlp_earlystop_e1_runs.csv"
POOLED_NOTE = ("Baseline tập trung gộp train của cả 5 ngân hàng, nên về lý thuyết không phụ thuộc "
               "alpha (alpha chỉ đổi cách chia, không đổi phân phối của tập gộp). Mỗi ô là mean ± "
               "std qua 15 lần chạy (3 alpha x 5 seed).")


def summary(df: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Local-only: trung bình các ngân hàng trong mỗi seed trước, rồi mới mean/std theo seed."""
    per_seed = df.groupby(KEYS + ["seed"])[metrics].mean()
    return per_seed.groupby(KEYS).agg(["mean", "std", "count"])


def fmt(s: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    return pd.DataFrame({m: s[m].apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
                         for m in metrics}).assign(n_seed=s[metrics[0]]["count"].astype(int))


def main_runs(runs: pd.DataFrame, local: str = lb.MAIN) -> pd.DataFrame:
    """e1_runs.csv với MLP tập trung thay bằng bản dừng sớm (bản chính) và MLP local thay bằng bản
    `local` (mặc định bản chính 100 epoch; "earlystop" = giữ dòng gốc của e1_runs.csv)."""
    is_mlp100 = (runs.setting == "central") & (runs.model == "mlp")
    out = pd.concat([runs[~is_mlp100], pd.read_csv(EARLYSTOP)], ignore_index=True)
    return out if local == "earlystop" else lb.replace_local_mlp(out, "ulb", local)


def local_versions(raw: pd.DataFrame) -> pd.DataFrame:
    """Phụ lục: AUPRC test toàn cục của MLP local theo từng bản (mean ± std qua seed của trung bình 5
    ngân hàng), kèm số ô sụp (AUPRC < 0,05) và XGBoost local để đối chiếu."""
    rows = []
    parts = {v: lb.runs("ulb", v) for v in lb.available("ulb")}
    parts["xgboost"] = raw[(raw.setting == "local") & (raw.model == "xgboost")]
    for name, d in parts.items():
        for (v, al), g in d.groupby(["variant", "alpha"]):
            s = g.groupby("seed").auprc.mean()
            rows.append({"variant": v, "alpha": al, "baseline": lb.LABEL.get(name, "XGBoost local"),
                         "auprc_mean": s.mean(), "auprc_std": s.std(ddof=1), "n_pairs": len(g),
                         "n_below_0.05": int((g.auprc < 0.05).sum()), "min_auprc": g.auprc.min()})
    return pd.DataFrame(rows).sort_values(["variant", "alpha", "baseline"], ascending=[True, False, True])


def central_pooled(runs: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Baseline tập trung gộp qua các alpha: mean ± std qua 15 lần chạy cho mỗi variant.

    `runs` phải là main_runs(...); dòng 'mlp_100ep' (phụ lục) lấy từ e1_runs.csv gốc.
    """
    raw = pd.read_csv(RES / "e1_runs.csv")
    mlp100 = raw[(raw.setting == "central") & (raw.model == "mlp")].assign(model="mlp_100ep")
    c = pd.concat([runs[runs.setting == "central"], mlp100])
    g = c.groupby(["variant", "model"])[metrics].agg(["mean", "std", "count"])
    return fmt(g, metrics).rename(columns={"n_seed": "n_runs"})


def collapse_cell(runs: pd.DataFrame, per_bank: pd.DataFrame, setting="fedavg", alpha=0.1,
                  variant="pure") -> pd.DataFrame:
    """FedAvg, alpha=0,1, pure: từng seed, vì mean ± std che mất việc có seed sụp hẳn.

    Tỉ lệ dữ liệu train của các ngân hàng có gian lận = tổng trọng số FedAvg của họ. Cột ge20
    chỉ tính ngân hàng có >= 20 ca, vì một ngân hàng lớn chỉ có 1-2 ca cũng làm cột đầu rất cao.
    """
    cell = runs[(runs.setting == setting) & (runs.variant == variant) & (runs.alpha == alpha)]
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
    raw = pd.read_csv(RES / "e1_runs.csv")
    runs = main_runs(raw)
    table = fmt(summary(runs)).sort_index(level=["variant", "alpha"], ascending=[True, False])
    table.to_csv(RES / "e1_summary.csv", encoding="utf-8-sig")
    print("Bảng chính (MLP tập trung = bản dừng sớm; MLP local = 100 epoch)\n" + table.to_string())

    pooled = central_pooled(runs)
    pooled.to_csv(RES / "e1_central_pooled.csv", encoding="utf-8-sig")
    print("\nBaseline tập trung, gộp 3 alpha\n" + pooled.to_string())
    print("Ghi chú:", POOLED_NOTE, "mlp_100ep chỉ vào phụ lục.")

    seeds = collapse_cell(raw, pd.read_csv(RES / "e1_per_bank.csv"))
    seeds.to_csv(RES / "e1_fedavg_alpha0.1_pure_by_seed.csv", index=False)
    print("\nFedAvg, alpha=0.1, pure, từng seed\n" + seeds.round(4).to_string(index=False))

    old = pd.concat([pd.read_csv(p) for p in sorted((RES / "legacy").glob("e1_*.csv"))])
    parts = {"cũ (test đổi theo seed, 42-46)": old, "mới": runs}
    if (RES / "e1_prepcheck_runs.csv").exists():
        parts["mới + chuẩn hoá cũ"] = pd.read_csv(RES / "e1_prepcheck_runs.csv")
    cmp = pd.concat({k: fmt(summary(d[d.alpha == 100]), ["auprc"])["auprc"]
                     for k, d in parts.items()}, axis=1)
    print("\nAUPRC, alpha=100\n" + cmp.to_string())

    # Phụ lục: MLP tập trung đủ 100 epoch, lấy epoch cuối, so với bản chính dừng sớm
    ms = ["auprc", "roc_auc", "f1"]
    mlp100 = raw[(raw.setting == "central") & (raw.model == "mlp")]
    both = pd.concat({"dừng sớm (chính)": fmt(summary(pd.read_csv(EARLYSTOP)), ms)[ms],
                      "100 epoch (phụ lục)": fmt(summary(mlp100), ms)[ms]}, axis=1)
    both = both.droplevel(["setting", "model"])
    both.to_csv(RES / "e1_central_mlp_appendix.csv", encoding="utf-8-sig")
    print("\nPhụ lục: MLP tập trung\n" + both.to_string())

    lv = local_versions(raw)
    lv.to_csv(RES / "e1_local_mlp_versions.csv", index=False, encoding="utf-8-sig")
    print("\nPhụ lục: các bản MLP local (và XGBoost local)\n" + lv.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
