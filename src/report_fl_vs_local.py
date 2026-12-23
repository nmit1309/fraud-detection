"""FedAvg (không DP) so với các mốc local-only, ULB và Sparkov, min20. Chạy sau run_e1/run_e3:
    python src/report_fl_vs_local.py

Ghi results/fl_vs_local.csv, mỗi dòng một (dataset, fl, comparator, alpha):
  fl          ULB:     "fedavg_100" (E1, 100 vòng, mốc chính) và "fedavg_300" (E3 v2 off cùng cấu hình,
                       300 vòng, chỉ alpha 1 và 0.1)
              Sparkov: "fedavg_300" (E3 Sparkov off 300 vòng, mốc chính vì 100 vòng chưa hội tụ) và
                       "fedavg_100" (E1, phụ lục)
              ULB thêm "fedprox_100": FedProx của E2 (mu = 0,01, 100 vòng; mu chọn trên val gộp của seed 0,
                       alpha 0.1, nên seed 0 không hoàn toàn độc lập với việc chọn)
  comparator  mlp_ep100 (MLP local bản chính), mlp_ep300 (độ nhạy cho FL 300 vòng), mlp_earlystop
              (phụ lục), xgboost (XGBoost local), local_best ("local chọn theo validation": MLP ep100 hoặc
              XGBoost, chọn theo val của chính ngân hàng; scripts/local_best.py), logreg (hồi quy logistic local), e5_single (chỉ ULB:
              v({i}) của E5, FedAvg một ngân hàng 100 vòng; không có test riêng), oracle_test_bound (CẬN
              TRÊN: mỗi ngân hàng lấy MLP ep100 hoặc XGBoost tốt hơn TRÊN TEST; dùng test để chọn nên chỉ là
              cận, KHÔNG phải mốc triển khai)
              main = True cho FL chính với mlp_ep100, xgboost, local_best.
  diff        hiệu cặp theo seed: AUPRC FL (test toàn cục) − trung bình 5 ngân hàng của mốc local
  ci_low/high CI 95 % t qua seed (n − 1 bậc tự do); p = t cặp hai phía qua seed
  p_holm      Holm qua các mức alpha trong cùng (dataset, fl, comparator) (3 mức; ULB fedavg_300: 2 mức)
  n_gain_global_pos / n_pairs   số cặp (ngân hàng, seed) có gain_global > 0 (cách đếm của E2)
  n_gain_own_pos / n_own        như trên nhưng AUPRC trên test RIÊNG của ngân hàng (bỏ ngân hàng không có
                                gian lận trong test); số phụ, rất nhiễu
Không tính CI trên 25 cặp: 5 ngân hàng cùng seed dùng chung một mô hình FL nên không độc lập.

Ghi thêm results/local_baseline_by_bank.csv: mỗi (dataset, alpha, variant, seed, bank_id) một dòng, AUPRC
trên test toàn cục (_global) và test riêng (_own) của mọi mốc local (local_best_model = mô hình được chọn;
e5_single_global = v({i}) của E5, chỉ ULB min20). Dùng cho E6.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

import local_baseline as lb
from data import ROOT

RES = ROOT / "results"
ALPHAS = [100.0, 1.0, 0.1]
# (dataset, tiền tố E3, file E1 có FedAvg 100 vòng và XGBoost/logreg local)
DATASETS = {"ulb": ("e3_v2", "e1_runs.csv"), "sparkov": ("e3_sparkov", "e1_sparkov_runs.csv")}
MAIN_FL = {"ulb": "fedavg_100", "sparkov": "fedavg_300"}


def holm(p) -> np.ndarray:
    """Hiệu chỉnh Holm–Bonferroni (step-down), giữ thứ tự đầu vào."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def fl_runs(ds) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """{tên FL: (dòng run, file theo ngân hàng)}, min20."""
    p, e1 = DATASETS[ds]
    r1, b1 = pd.read_csv(RES / e1), pd.read_csv(RES / e1.replace("_runs", "_per_bank"))
    out = {"fedavg_100": (r1[(r1.setting == "fedavg") & (r1.variant == "min20")], b1)}
    r3, b3 = pd.read_csv(RES / f"{p}_runs.csv"), pd.read_csv(RES / f"{p}_per_bank.csv")
    off300 = r3[(r3.dp == False) & (r3.rounds == 300) & r3.max_grad_norm.isna() & (r3.variant == "min20")]  # noqa: E712
    out["fedavg_300"] = (off300, b3)
    if ds == "ulb" and (RES / "e2_runs.csv").exists():  # FedProx của E2 (mu = 0,01), cùng 100 vòng với FedAvg E1
        r2, b2 = pd.read_csv(RES / "e2_runs.csv"), pd.read_csv(RES / "e2_per_bank.csv")
        fp = r2[(r2.setting == "fedprox") & np.isclose(r2.mu, 0.01) & (r2.variant == "min20")]
        if fp.duplicated(["alpha", "seed"]).any():
            raise SystemExit("e2_runs.csv: FedProx mu = 0,01 trùng (alpha, seed)")
        out["fedprox_100"] = (fp, b2)
    return out


def comparators(ds) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """{tên mốc: (dòng local, file theo ngân hàng)}, min20. Bỏ các bản chẩn đoán (lb.DIAGNOSTIC).
    local_best: chọn MLP ep100 / XGBoost theo val của ngân hàng. e5_single (chỉ ULB): v({i}) của E5, không có
    AUPRC trên test riêng (file theo ngân hàng rỗng)."""
    out = {}
    for v in lb.available(ds):
        if v in lb.DIAGNOSTIC:
            continue
        out["local_best" if v == "best" else f"mlp_{v}"] = (lb.runs(ds, v, "min20"), lb.per_bank(ds, v))
    e1 = DATASETS[ds][1]
    r, b = pd.read_csv(RES / e1), pd.read_csv(RES / e1.replace("_runs", "_per_bank"))
    for m in ("xgboost", "logreg"):
        out[m] = (r[(r.setting == "local") & (r.model == m) & (r.variant == "min20")], b)
    if ds == "ulb" and (RES / "e5_coalitions.csv").exists():
        e5 = lb.e5_single(RES)
        e5 = e5[e5.variant == "min20"].assign(run_id=lambda d: "e5_single_" + d.index.astype(str))
        out["e5_single"] = (e5, pd.DataFrame(columns=["run_id", "bank_id", "auprc"]))
    ch = RES / "local_best_choice.csv"
    if ch.exists():  # CẬN TRÊN chọn theo TEST: không phải mốc triển khai được
        c = pd.read_csv(ch)
        c = c[c.dataset == ds]
        if len(c):
            o = pd.DataFrame({"alpha": c.alpha, "seed": c.seed, "bank": c.bank_id, "auprc": c.test_oracle_bound,
                              "run_id": "oracle_" + c.run_id})
            out["oracle_test_bound"] = (o, pd.DataFrame(columns=["run_id", "bank_id", "auprc"]))
    return out


def own_auprc(runs, bank, by_bank: bool) -> pd.DataFrame:
    """AUPRC trên test riêng: (alpha, seed, bank_id, own). by_bank: mỗi run_id là một ngân hàng (local)."""
    b = bank[["run_id", "bank_id", "auprc"]].rename(columns={"auprc": "own"})
    cols = ["run_id", "alpha", "seed"] + (["bank"] if by_bank else [])
    m = runs[cols].merge(b, on="run_id")
    if by_bank:
        m = m[m.bank == m.bank_id]
    return m[["alpha", "seed", "bank_id", "own"]]


def table() -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        comps = comparators(ds)
        for fl, (fr, fb) in fl_runs(ds).items():
            f_own = own_auprc(fr, fb, by_bank=False)
            f = fr.set_index(["alpha", "seed"]).auprc
            for comp, (lr, lbk) in comps.items():
                l_own = own_auprc(lr, lbk, by_bank=True)
                block = []
                for al in ALPHAS:
                    g = lr[lr.alpha == al]
                    if al not in f.index.get_level_values(0) or g.empty:
                        continue
                    per_seed = g.groupby("seed").auprc.mean()
                    fa = f.loc[al].reindex(per_seed.index)
                    if fa.isna().any():
                        raise SystemExit(f"{ds} {fl} alpha={al}: thiếu seed {list(fa[fa.isna()].index)}")
                    d = fa - per_seed
                    n = len(d)
                    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                    gain = fa.reindex(g.seed).to_numpy() - g.auprc.to_numpy()
                    own = (f_own[f_own.alpha == al].merge(l_own[l_own.alpha == al], on=["alpha", "seed", "bank_id"],
                                                          suffixes=("_fl", "_loc")).dropna())
                    go = own.own_fl - own.own_loc
                    block.append({"dataset": ds, "fl": fl, "comparator": comp, "alpha": al,
                                  "main": fl == MAIN_FL[ds] and comp in ("mlp_ep100", "xgboost", "local_best"),
                                  "n_seed": n, "fl_mean": fa.mean(), "local_mean": per_seed.mean(),
                                  "diff": d.mean(), "ci_low": d.mean() - half, "ci_high": d.mean() + half,
                                  "p": stats.ttest_1samp(d, 0).pvalue, "seeds_won": int((d > 0).sum()),
                                  "n_gain_global_pos": int((gain > 0).sum()), "n_pairs": len(gain),
                                  "n_gain_own_pos": int((go > 0).sum()), "n_own": len(go)})
                if block:
                    adj = holm([b["p"] for b in block])
                    for b, a in zip(block, adj):
                        b["p_holm"] = a
                    rows += block
    cols = ["dataset", "fl", "comparator", "alpha", "main", "n_seed", "fl_mean", "local_mean", "diff", "ci_low",
            "ci_high", "p", "p_holm", "seeds_won", "n_gain_global_pos", "n_pairs", "n_gain_own_pos", "n_own"]
    return pd.DataFrame(rows)[cols]


def by_bank() -> pd.DataFrame:
    """Mọi mốc local theo (dataset, alpha, variant, seed, bank_id): AUPRC test toàn cục và test riêng."""
    out = []
    for ds in DATASETS:
        e1 = DATASETS[ds][1]
        r, b = pd.read_csv(RES / e1), pd.read_csv(RES / e1.replace("_runs", "_per_bank"))
        parts = {("local_best" if v == "best" else f"mlp_{v}"): (lb.runs(ds, v), lb.per_bank(ds, v))
                 for v in lb.available(ds) if v not in lb.DIAGNOSTIC}
        parts |= {m: (r[(r.setting == "local") & (r.model == m)], b) for m in ("xgboost", "logreg")}
        wide = None
        for name, (lr, lbk) in parts.items():
            m = lr[["run_id", "alpha", "variant", "seed", "bank", "n_fraud_train", "auprc"]].merge(
                lbk[["run_id", "bank_id", "auprc", "n_fraud_test"]], on="run_id", suffixes=("", "_own"))
            extra = ["model"] if name == "local_best" else []
            m = lr[["run_id", "alpha", "variant", "seed", "bank", "n_fraud_train", "auprc"] + extra].merge(
                lbk[["run_id", "bank_id", "auprc", "n_fraud_test"]], on="run_id", suffixes=("", "_own"))
            m = m[m.bank == m.bank_id].rename(columns={"auprc": f"{name}_global", "auprc_own": f"{name}_own",
                                                       "model": f"{name}_model"})
            m = m[["alpha", "variant", "seed", "bank_id", "n_fraud_train", "n_fraud_test",
                   f"{name}_global", f"{name}_own"] + [f"{name}_{c}" for c in extra]]
            wide = m if wide is None else wide.merge(m, on=["alpha", "variant", "seed", "bank_id", "n_fraud_train",
                                                            "n_fraud_test"], how="outer")
        if ds == "ulb" and (RES / "e5_coalitions.csv").exists():  # v({i}) của E5: chỉ test toàn cục
            e5 = lb.e5_single(RES).rename(columns={"bank": "bank_id", "auprc": "e5_single_global"})
            wide = wide.merge(e5, on=["alpha", "variant", "seed", "bank_id"], how="left")
        out.append(wide.assign(dataset=ds))
    t = pd.concat(out, ignore_index=True)
    t["bank_id"] = t.bank_id.astype(int)
    cols = ["dataset", "alpha", "variant", "seed", "bank_id", "n_fraud_train", "n_fraud_test"]
    return t[cols + [c for c in t.columns if c not in cols]].sort_values(
        ["dataset", "variant", "alpha", "seed", "bank_id"], ascending=[False, True, False, True, True])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    t = table()
    t.to_csv(RES / "fl_vs_local.csv", index=False)
    print("FedAvg (không DP) − mốc local, min20 (hiệu cặp theo seed, CI 95 % t, p Holm qua alpha)\n"
          + t.round(4).to_string(index=False))
    print("Đã lưu:", RES / "fl_vs_local.csv")
    bb = by_bank()
    bb.to_csv(RES / "local_baseline_by_bank.csv", index=False)
    print("Đã lưu:", RES / "local_baseline_by_bank.csv", f"({len(bb)} dòng)")


if __name__ == "__main__":
    main()
