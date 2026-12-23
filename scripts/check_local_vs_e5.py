"""Đối chiếu MLP local bản chính (100 epoch cố định, results/e1_local_ep100_runs.csv) với v({i}) của E5:
FedAvg chỉ với ngân hàng i, 100 vòng x 1 epoch, AUPRC test toàn cục ở vòng cuối (ULB, min20).
Hai thứ gần như cùng một quy trình train (100 lần 1 epoch trên dữ liệu của i, lấy mô hình cuối), khác ở
chỗ FedAvg khởi tạo lại optimizer Adam mỗi vòng và thứ tự batch. Quy tắc dừng (chốt 23/12/2026):
lệch trung bình |MLP local − v({i})| > 0,02 ở một alpha thì DỪNG, không dùng bản 100 epoch làm mốc.

Nguồn v({i}):
  - có results/e5_coalitions.csv (nhánh E5 của Hùng): so từng cặp (alpha, seed, bank) và trung bình;
  - không có: dùng trung bình đã công bố trong results/e5_value_by_size.csv (size = 1) của nhánh E5:
    0,728 (alpha 100), 0,685 (alpha 1), 0,670 (alpha 0,1).

    python scripts/check_local_vs_e5.py [--e5 PATH_TO_e5_coalitions.csv] [--version ep100_adamreset]
Ghi results/local_mlp_vs_e5.csv (bản ep100) hoặc results/local_mlp_{version}_vs_e5.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

import local_baseline as lb  # noqa: E402

E5_MEAN = {100.0: 0.7279960918446597, 1.0: 0.6846399158416416, 0.1: 0.6695191644476273}
TOL = 0.02


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--e5", default=str(ROOT / "results" / "e5_coalitions.csv"))
    ap.add_argument("--version", default="ep100", help="bản MLP local (src/local_baseline.py)")
    a = ap.parse_args()
    loc = lb.runs("ulb", a.version, "min20")[["alpha", "seed", "bank", "auprc"]]
    loc = loc.rename(columns={"bank": "bank_id", "auprc": "local_ep100"})
    loc["bank_id"] = loc.bank_id.astype(int)
    rows, pairs = [], None
    if Path(a.e5).exists():
        c = pd.read_csv(a.e5, dtype={"banks": str}, keep_default_na=False)
        c = c[(c.variant == "min20") & c.banks.str.fullmatch(r"\d")]
        e5 = c.assign(bank_id=c.banks.astype(int), v_i=pd.to_numeric(c.final_round_auprc))
        pairs = loc.merge(e5[["alpha", "seed", "bank_id", "v_i"]], on=["alpha", "seed", "bank_id"], how="left")
        if pairs.v_i.isna().any():
            raise SystemExit("Thiếu v({i}) cho một số (alpha, seed, bank)")
        pairs["diff"] = pairs.local_ep100 - pairs.v_i
        print("Nguồn v({i}):", a.e5, "(từng cặp)")
    else:
        print("Không có", a.e5, "-> dùng trung bình đã công bố của E5 (e5_value_by_size.csv, size = 1)")
    for al in (100.0, 1.0, 0.1):
        g = loc[loc.alpha == al]
        ref = pairs[pairs.alpha == al].v_i.mean() if pairs is not None else E5_MEAN[al]
        row = {"alpha": al, "n_pairs": len(g), "local_ep100_mean": g.local_ep100.mean(), "e5_v_i_mean": ref,
               "diff_mean": g.local_ep100.mean() - ref, "n_local_below_0.05": int((g.local_ep100 < 0.05).sum())}
        if pairs is not None:
            d = pairs[pairs.alpha == al]["diff"]
            row |= {"abs_diff_median": d.abs().median(), "abs_diff_max": d.abs().max()}
        row["ok"] = abs(row["diff_mean"]) <= TOL
        rows.append(row)
    t = pd.DataFrame(rows)
    out = ROOT / "results" / ("local_mlp_vs_e5.csv" if a.version == "ep100" else f"local_mlp_{a.version}_vs_e5.csv")
    t.to_csv(out, index=False)
    print("Bản:", a.version, "->", out.name)
    print(t.round(4).to_string(index=False))
    if not t.ok.all():
        raise SystemExit(f"DỪNG: lệch trung bình > {TOL} ở alpha {t[~t.ok].alpha.tolist()}")
    print(f"Đạt: lệch trung bình <= {TOL} ở cả 3 alpha")


if __name__ == "__main__":
    main()
