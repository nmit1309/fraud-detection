"""Bảng E3 v2 đặt cạnh E3 v1 (theo ε × alpha). Chạy SAU report_e3.py cho cả hai config:
    python src/report_e3.py --config configs/e3_v1.yaml
    python src/report_e3.py
    python scripts/e3_compare_v1_v2.py

Đọc results/e3_v1_summary.csv và results/e3_v2_summary.csv; ghi results/e3_v1_v2_compare.csv và in
bảng markdown (AUPRC toàn cục mean ± std, AUPRC ngân hàng tệ nhất mean ± std, số lần sụp).
Mốc off: "off (E1, 100 vòng)" có ở cả hai bản (cùng run_id với FedAvg E1); "off (300 vòng)" chỉ có ở v2
(cùng rounds, lr với cấu hình DP v2). Off và clip-only không có đảm bảo DP (ε = ∞), nên không ghi δ.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["off_same_cfg", "off", "clip_only", "8", "4", "2", "1", "0.5"]
LABEL = {"off_same_cfg": "off (300 vòng)", "off": "off (E1, 100 vòng)", "clip_only": "clip-only"}


def vn(s) -> str:
    """Dấu thập phân kiểu Việt cho bảng markdown."""
    return str(s).replace(".", ",") if isinstance(s, str) else ("–" if pd.isna(s) else str(s))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = ROOT / "results"
    parts = []
    for ver in ("v1", "v2"):
        s = pd.read_csv(res / f"e3_{ver}_summary.csv", dtype={"mode": str})
        s["mode"] = s["mode"].replace({"8.0": "8", "4.0": "4", "2.0": "2", "1.0": "1"})
        parts.append(s[["alpha", "mode", "n_runs", "n_collapsed", "auprc", "worst_bank_auprc"]]
                     .set_index(["alpha", "mode"]).add_prefix(f"{ver}_"))
    t = parts[0].join(parts[1], how="outer").reset_index()
    t["o"] = t["mode"].map({m: i for i, m in enumerate(ORDER)})
    t = t.sort_values(["alpha", "o"], ascending=[False, True]).drop(columns="o")
    t.to_csv(res / "e3_v1_v2_compare.csv", index=False, encoding="utf-8-sig")

    print("| α | Mode | v1: AUPRC toàn cục | v2: AUPRC toàn cục | v1: ngân hàng tệ nhất | v2: ngân hàng tệ nhất "
          "| v1: sụp | v2: sụp |")
    print("|---|---|---|---|---|---|---|---|")
    for r in t.itertuples():
        mode = LABEL.get(r.mode, f"ε = {vn(r.mode)}")
        sup = [("–" if pd.isna(c) else f"{int(c)}/{int(n)}")
               for c, n in ((r.v1_n_collapsed, r.v1_n_runs), (r.v2_n_collapsed, r.v2_n_runs))]
        print(f"| {vn(f'{r.alpha:g}')} | {mode} | {vn(r.v1_auprc)} | {vn(r.v2_auprc)} | "
              f"{vn(r.v1_worst_bank_auprc)} | {vn(r.v2_worst_bank_auprc)} | {sup[0]} | {sup[1]} |")


if __name__ == "__main__":
    main()
