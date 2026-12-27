"""E1 trên Sparkov, đặt cạnh ULB, và kiểm tra rò rỉ theo thẻ. Chạy: python src/report_e1_sparkov.py

Cùng cách tổng hợp với ULB:
  - local-only: trung bình 5 ngân hàng trong mỗi seed rồi mean ± std qua seed (report_e1.summary);
  - MLP tập trung bản chính là bản dừng sớm (ULB: results/legacy/...; Sparkov: e1_sparkov_ep100_runs.csv);
  - Sparkov, MLP tập trung: bản chính trần 100 epoch (e1_sparkov_ep100_runs.csv, dừng sớm patience 5), vì
    trần 30 bị chạm ở phần lớn lần chạy (scripts/mlp_epochs.py); bản trần 30 (e1_sparkov_runs.csv) ở phụ lục;
  - MLP local (cả hai dataset, từ 23/12/2026): bản chính 100 epoch CỐ ĐỊNH, lấy epoch cuối
    (local_baseline.MAIN; Sparkov: e1_sparkov_local_ep100_runs.csv). Bản dừng sớm (trần 30 và trần 100) chỉ
    còn ở bảng trước/sau e1_sparkov_mlp_cap.csv (phụ lục);
  - FedAvg so với MLP local: hiệu cặp theo seed (FedAvg − trung bình MLP local 5 ngân hàng), CI t
    95 % (4 bậc tự do), và gain_global theo từng (ngân hàng, seed) như E2: AUPRC FedAvg − AUPRC MLP
    local của chính ngân hàng đó, cả hai trên test toàn cục.
Ghi results/e1_sparkov_summary.csv, e1_sparkov_central_pooled.csv, e1_fedavg_vs_local_both.csv,
e1_sparkov_leak_check.csv, e1_sparkov_mlp_cap.csv.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

import local_baseline as lb
from data import ROOT
from report_e1 import fmt, main_runs, summary

RES = ROOT / "results"
METRICS = ["auprc", "roc_auc", "f1"]


def with_cap100(runs: pd.DataFrame) -> pd.DataFrame:
    """Thay MLP tập trung và MLP local (trần 30) bằng bản trần 100; giữ XGBoost, LR, FedAvg."""
    ep = pd.read_csv(RES / "e1_sparkov_ep100_runs.csv")
    drop = runs.setting.isin(["central", "local"]) & (runs.model == "mlp")
    return pd.concat([runs[~drop], ep], ignore_index=True)


def load() -> dict[str, pd.DataFrame]:
    """ULB: report_e1.main_runs (MLP tập trung dừng sớm, MLP local 100 epoch). Sparkov: MLP tập trung trần 100
    (dừng sớm), MLP local 100 epoch cố định (bản chính, local_baseline.MAIN)."""
    return {"ulb": main_runs(pd.read_csv(RES / "e1_runs.csv")),
            "sparkov": lb.replace_local_mlp(with_cap100(pd.read_csv(RES / "e1_sparkov_runs.csv")), "sparkov")}


def cap_compare() -> pd.DataFrame:
    """Sparkov, trần 30 so với trần 100 epoch: MLP tập trung, MLP local, FedAvg − MLP local."""
    r30 = pd.read_csv(RES / "e1_sparkov_runs.csv")
    rows = []
    for cap, runs in ((30, r30), (100, with_cap100(r30))):
        vs = fedavg_vs_local(runs).set_index(["alpha", "variant"])
        cen = runs[(runs.setting == "central") & (runs.model == "mlp")].groupby(["alpha", "variant"]).auprc
        vs["central_mlp"], vs["central_mlp_std"] = cen.mean(), cen.std()
        rows.append(vs.reset_index().assign(cap=cap))
    out = pd.concat(rows)
    cols = ["variant", "alpha", "cap", "central_mlp", "central_mlp_std", "local_mlp", "fedavg", "diff",
            "ci_low", "ci_high", "seeds_won", "gain_global_pos"]
    return out[cols].sort_values(["variant", "alpha", "cap"], ascending=[True, False, True])


def t_ci(x: np.ndarray) -> tuple[float, float]:
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - half, x.mean() + half


def fedavg_vs_local(runs: pd.DataFrame) -> pd.DataFrame:
    fl = runs[(runs.setting == "fedavg")].set_index(["alpha", "variant", "seed"]).sort_index().auprc
    loc = runs[(runs.setting == "local") & (runs.model == "mlp")]
    rows = []
    for (alpha, variant), g in loc.groupby(["alpha", "variant"]):
        per_seed = g.groupby("seed").auprc.mean()
        f = fl.loc[(alpha, variant)].reindex(per_seed.index)
        diff = (f - per_seed).to_numpy()
        gain = pd.Series(f.loc[g.seed].to_numpy() - g.auprc.to_numpy())  # mỗi (ngân hàng, seed)
        lo, hi = t_ci(diff)
        rows.append({"alpha": alpha, "variant": variant, "fedavg": f.mean(),
                     "local_mlp": per_seed.mean(), "diff": diff.mean(), "ci_low": lo, "ci_high": hi,
                     "seeds_won": f"{int((diff > 0).sum())}/{len(diff)}",
                     "gain_global_pos": f"{int((gain > 0).sum())}/{len(gain)}",
                     "gain_global_min": gain.min(), "gain_global_median": gain.median()})
    return pd.DataFrame(rows)


def leak_check() -> pd.DataFrame:
    rand = pd.read_csv(RES / "e1_sparkov_runs.csv")
    card = pd.read_csv(RES / "e1_sparkov_card_runs.csv")
    rows = []
    for setting, model in (("central", "xgboost"), ("fedavg", "mlp")):
        sel = lambda d: d[(d.setting == setting) & (d.model == model) & (d.alpha == 1)  # noqa: E731
                          & (d.variant == "min20")].set_index("seed").sort_index()
        r, c = sel(rand), sel(card)
        assert list(r.index) == list(c.index) == [0, 1, 2, 3, 4]
        for m in ("auprc", "roc_auc"):
            d = (c[m] - r[m]).to_numpy()
            lo, hi = t_ci(d)
            rows.append({"setting": setting, "model": model, "metric": m,
                         "random_mean": r[m].mean(), "random_std": r[m].std(),
                         "card_mean": c[m].mean(), "card_std": c[m].std(),
                         "diff_card_minus_random": d.mean(), "ci_low": lo, "ci_high": hi,
                         "seeds_card_lower": f"{int((d < 0).sum())}/5"})
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    data = load()
    sp = data["sparkov"]
    table = fmt(summary(sp, METRICS), METRICS).sort_index(level=["variant", "alpha"],
                                                         ascending=[True, False])
    table.to_csv(RES / "e1_sparkov_summary.csv", encoding="utf-8-sig")
    print("Sparkov, E1 (MLP tập trung = dừng sớm, trần 100; MLP local = 100 epoch cố định)\n" + table.to_string())

    cc = cap_compare()
    cc.to_csv(RES / "e1_sparkov_mlp_cap.csv", index=False)
    print("\nSparkov: MLP trần 30 (phụ lục) so với trần 100 (chính)\n" + cc.round(4).to_string(index=False))

    both = []
    for ds, runs in data.items():
        c = runs[runs.setting == "central"]
        g = c.groupby(["variant", "model"])[METRICS].agg(["mean", "std", "count"])
        both.append(fmt(g, METRICS).rename(columns={"n_seed": "n_runs"}).assign(dataset=ds))
    pooled = pd.concat(both)
    pooled.to_csv(RES / "e1_sparkov_central_pooled.csv", encoding="utf-8-sig")
    print("\nTập trung, gộp 3 alpha (15 lần chạy mỗi ô)\n" + pooled.to_string())

    vs = pd.concat([fedavg_vs_local(r).assign(dataset=ds) for ds, r in data.items()])
    vs.to_csv(RES / "e1_fedavg_vs_local_both.csv", index=False)
    print("\nFedAvg so với MLP local (AUPRC test toàn cục)\n" + vs.round(4).to_string(index=False))

    leak = leak_check()
    leak.to_csv(RES / "e1_sparkov_leak_check.csv", index=False)
    print("\nRò rỉ theo thẻ (alpha = 1, min20, seed 0-4): test tách theo thẻ − test ngẫu nhiên\n"
          + leak.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
