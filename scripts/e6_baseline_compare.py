"""E6 trước/sau khi đổi mốc local (dừng sớm -> MLP local 100 epoch) và độ nhạy theo mốc. Chỉ đọc CSV.
Chạy sau `python src/run_e6.py --baseline B` cho từng mốc B (xem BASELINES trong src/run_e6.py):

    python scripts/e6_baseline_compare.py

Ghi:
  results/e6_free_rider_old_new.csv  mỗi (alpha, seed, bank_id): lợi ích không DP, đóng góp leave-one-out (không
        đổi), nhóm với mốc cũ (earlystop) và mốc mới (ep100), AUPRC local cũ/mới, gain_own mới (mô tả), cờ
        collapsed_old (một trong 5 ô MLP local cũ bị sụp: AUPRC < 0,05 trên test toàn cục), cờ group_changed.
  results/e6_baseline_sensitivity.csv  mỗi (mốc, alpha): số cặp tham gia ở k = 0 (chọn ε tốt nhất) và ở từng ε
        cố định, số cặp tham gia ở k = 0,05 / 0,1 / 0,2 (3 dạng chi phí), số cặp mỗi nhóm free-rider, số
        free-rider còn tham gia ở k = 0,1, tương quan hạng lợi ích – đóng góp.
Mốc "earlystop" là bản cũ; ε, k, 3 dạng chi phí, eps_cap = 16 và quy tắc chia nhóm theo trung vị giữ nguyên.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KEY = ["alpha", "seed", "bank_id"]
BASELINES = {"earlystop": "_earlystop", "ep100": "", "ep300": "_ep300", "xgb_local": "_xgb_local",
             "local_best": "_local_best", "e5_single": "_e5_single"}
COLLAPSE = 0.05


def old_new() -> pd.DataFrame:
    old = pd.read_csv(RES / "e6_free_rider_pairs_earlystop.csv")
    new = pd.read_csv(RES / "e6_free_rider_pairs.csv")
    if not np.allclose(old.sort_values(KEY).contrib.to_numpy(), new.sort_values(KEY).contrib.to_numpy(), atol=0):
        raise SystemExit("Đóng góp leave-one-out (E5) phải giống hệt nhau giữa hai mốc")
    d = old[KEY + ["contrib", "gain_nodp", "group", "local_auprc_global"]].merge(
        new[KEY + ["gain_nodp", "group", "local_auprc_global", "gain_own_nodp"]], on=KEY, suffixes=("_old", "_new"))
    d["collapsed_old"] = d.local_auprc_global_old < COLLAPSE
    d["group_changed"] = d.group_old != d.group_new
    d = d.rename(columns={"local_auprc_global_old": "local_old_earlystop", "local_auprc_global_new": "local_new_ep100",
                          "gain_own_nodp": "gain_own_nodp_new"})
    cols = KEY + ["collapsed_old", "local_old_earlystop", "local_new_ep100", "gain_nodp_old", "gain_nodp_new",
                  "gain_own_nodp_new", "contrib", "group_old", "group_new", "group_changed"]
    return d[cols].sort_values(KEY, ascending=[False, True, True])


def rho(pairs) -> pd.Series:
    r = pairs.assign(rg=pairs.groupby(["alpha", "seed"]).gain_nodp.rank(),
                     rs=pairs.groupby(["alpha", "seed"]).contrib.rank())
    return r.groupby(["alpha", "seed"]).apply(lambda x: x.rg.corr(x.rs), include_groups=False).groupby("alpha").mean()


def sensitivity() -> pd.DataFrame:
    rows = []
    for name, sfx in BASELINES.items():
        if not (RES / f"e6_best_choice{sfx}.csv").exists():
            print(f"Bỏ qua mốc {name}: chưa có e6_best_choice{sfx}.csv")
            continue
        best = pd.read_csv(RES / f"e6_best_choice{sfx}.csv")
        part = pd.read_csv(RES / f"e6_participation{sfx}.csv")
        fr = pd.read_csv(RES / f"e6_free_rider{sfx}.csv")
        pairs = pd.read_csv(RES / f"e6_free_rider_pairs{sfx}.csv")
        rh = rho(pairs)
        for al, b in best.groupby("alpha"):
            row = {"baseline": name, "alpha": al, "n_pairs": int(b.n_pairs.iloc[0])}
            row["k0_join_best"] = int(b[(b.k == 0) & (b.cost_form == "linear")].n_join.iloc[0])
            p0 = part[(part.alpha == al) & (part.k == 0) & (part.cost_form == "linear")]
            row |= {f"k0_join_eps_{'inf' if np.isinf(e) else f'{e:g}'}": int(n) for e, n in zip(p0.eps, p0.n_join)}
            for k in (0.05, 0.1, 0.2):
                for form in ("linear", "log", "saturating"):
                    row[f"join_k{k:g}_{form}"] = int(b[np.isclose(b.k, k) & (b.cost_form == form)].n_join.iloc[0])
            g = pairs[pairs.alpha == al].group.value_counts()
            row |= {f"n_{grp}": int(g.get(grp, 0)) for grp in ("free_rider", "other", "under_rewarded")}
            f1 = fr[(fr.alpha == al) & np.isclose(fr.k, 0.1) & (fr.cost_form == "linear")].set_index("group")
            row["free_rider_join_k0.1_linear"] = f"{int(f1.n_join_best['free_rider'])}/{int(f1.n_pairs['free_rider'])}"
            row["under_rewarded_join_k0.1_linear"] = (f"{int(f1.n_join_best['under_rewarded'])}/"
                                                      f"{int(f1.n_pairs['under_rewarded'])}")
            row["rho_gain_contrib"] = rh.get(al, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    on = old_new()
    on.to_csv(RES / "e6_free_rider_old_new.csv", index=False)
    print("Free-rider: nhóm theo mốc cũ (earlystop) và mới (ep100). * = ô MLP local cũ từng sụp")
    show = on.assign(mark=np.where(on.collapsed_old, "*", ""))
    print(show.round(3).to_string(index=False))
    print("\nSố cặp mỗi nhóm, cũ -> mới:")
    print(pd.crosstab([on.alpha, on.group_old], on.group_new).to_string())
    print("\n5 ô từng sụp:")
    print(on[on.collapsed_old].round(3).to_string(index=False))
    fr_old = on[on.group_old == "free_rider"]
    print(f"\nfree_rider cũ: {len(fr_old)} cặp, {int(fr_old.collapsed_old.sum())} là ô từng sụp; "
          f"còn là free_rider với mốc mới: {int((fr_old.group_new == 'free_rider').sum())}")
    print("Đã lưu:", RES / "e6_free_rider_old_new.csv")
    s = sensitivity()
    s.to_csv(RES / "e6_baseline_sensitivity.csv", index=False)
    print("\nĐộ nhạy theo mốc local:\n" + s.round(3).to_string(index=False))
    print("Đã lưu:", RES / "e6_baseline_sensitivity.csv")


if __name__ == "__main__":
    main()
