"""Ô nào trong nhóm free_rider của E6 trùng với 5 ô MLP local (bản dừng sớm cũ) bị sụp.

KHÔNG thay E6 (của Hùng): chỉ tái tạo đúng phân nhóm của run_e6.free_rider_groups (đóng góp leave-one-out
v(N) − v(N∖{i}) từ e5_coalitions.csv; lợi ích không DP = gain_global của mode "off" (FedAvg 100 vòng) với
mốc MLP local CŨ (dừng sớm); free_rider = lợi ích > trung vị và đóng góp < trung vị trong cùng (alpha, seed);
under_rewarded = ngược lại) rồi đánh dấu ô sụp (AUPRC MLP local cũ < 0,05 trên test toàn cục).
Số cặp mỗi nhóm phải trùng results/e6_free_rider_groups.csv của nhánh E5/E6 (in ra để đối chiếu).

    python scripts/free_rider_vs_collapsed.py --e5 PATH/e5_coalitions.csv
        [--gain results/e3_v2_bank_gain_earlystop.csv]
Ghi results/e6_free_rider_vs_collapsed.csv (mọi cặp alpha 1 và 0,1, kèm nhóm và cờ sụp).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import local_baseline as lb  # noqa: E402

KEY = ["alpha", "seed", "bank_id"]
COLLAPSE = 0.05


def loo(path) -> pd.DataFrame:
    c = pd.read_csv(path, dtype={"banks": str}, keep_default_na=False)
    c = c[c.variant == "min20"].assign(v=lambda x: pd.to_numeric(x.final_round_auprc))
    rows, full = [], frozenset(range(5))
    for (al, sd), g in c.groupby(["alpha", "seed"]):
        v = {frozenset(int(x) for x in b.split("|")) if b else frozenset(): x for b, x in zip(g.banks, g.v)}
        rows += [{"alpha": al, "seed": sd, "bank_id": i, "contrib": v[full] - v[full - {i}]} for i in range(5)]
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--e5", required=True, help="e5_coalitions.csv của nhánh E5/E6")
    ap.add_argument("--gain", default=str(ROOT / "results" / "e3_v2_bank_gain_earlystop.csv"),
                    help="gain_global với mốc MLP local cũ (dừng sớm), như E6 đã dùng")
    a = ap.parse_args()
    g = pd.read_csv(a.gain, dtype={"mode": str})
    g = g[(g["mode"] == "off") & g.alpha.isin([1.0, 0.1])]
    ref = g.assign(bank_id=g.bank_id.astype(int))[KEY + ["gain_global"]].rename(columns={"gain_global": "gain_nodp"})
    d = ref.merge(loo(a.e5), on=KEY, how="left")
    if d.contrib.isna().any():
        raise SystemExit("Thiếu đóng góp E5 cho một số cặp")
    med = d.groupby(["alpha", "seed"])[["gain_nodp", "contrib"]].transform("median")
    d["group"] = np.select([(d.gain_nodp > med.gain_nodp) & (d.contrib < med.contrib),
                            (d.contrib > med.contrib) & (d.gain_nodp < med.gain_nodp)],
                           ["free_rider", "under_rewarded"], default="other")
    old = lb.runs("ulb", "earlystop", "min20")[["alpha", "seed", "bank", "auprc"]]
    old = old.rename(columns={"bank": "bank_id", "auprc": "local_earlystop"}).astype({"bank_id": int})
    new = lb.runs("ulb", "ep100", "min20")[["alpha", "seed", "bank", "auprc"]]
    new = new.rename(columns={"bank": "bank_id", "auprc": "local_ep100"}).astype({"bank_id": int})
    d = d.merge(old, on=KEY).merge(new, on=KEY, how="left")
    d["collapsed_earlystop"] = d.local_earlystop < COLLAPSE
    d = d.sort_values(["alpha", "seed", "bank_id"], ascending=[False, True, True])
    d.to_csv(ROOT / "results" / "e6_free_rider_vs_collapsed.csv", index=False)
    print("Số cặp mỗi nhóm (phải trùng e6_free_rider_groups.csv của nhánh E5/E6):")
    print(d.groupby(["alpha", "group"]).size().unstack(fill_value=0).to_string())
    print("\n5 ô sụp và nhóm E6 của chúng:")
    print(d[d.collapsed_earlystop].round(4).to_string(index=False))
    fr = d[d.group == "free_rider"]
    print(f"\nNhóm free_rider: {len(fr)} cặp, trong đó {int(fr.collapsed_earlystop.sum())} là ô sụp:")
    print(fr.round(4).to_string(index=False))
    print("Đã lưu:", ROOT / "results" / "e6_free_rider_vs_collapsed.csv")


if __name__ == "__main__":
    main()
