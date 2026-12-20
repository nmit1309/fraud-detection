"""Phụ lục E5, không train: dùng lại 32 giá trị liên minh trong results/e5_coalitions.csv.

    python scripts/e5_appendix.py

(a) Kiểm tra người chơi vô dụng: thêm ngân hàng thứ 6 không góp gì (v(S ∪ {d}) = v(S)).
    Shapley phải cho d đúng 0 và không đổi phần của 5 ngân hàng còn lại; chia đều thì cho d 1/6.
(b) Shapley Monte Carlo (lấy mẫu hoán vị) trên cùng các giá trị v(S): sai số so với bản chính xác
    theo số hoán vị.
Ghi results/e5_appendix_dummy.csv và results/e5_appendix_montecarlo.csv.
"""
import sys
from itertools import permutations  # noqa: F401  (giữ cho dễ mở rộng)
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shapley import shapley  # noqa: E402

N = 5
M_GRID = [5, 10, 20, 50, 100, 500]
REPEATS = 200


def shapley_mc(n, v, m, rng):
    """Shapley ước lượng từ m hoán vị ngẫu nhiên: trung bình đóng góp biên theo thứ tự vào."""
    phi = np.zeros(n)
    for _ in range(m):
        order, S, prev = rng.permutation(n), frozenset(), v(frozenset())
        for i in order:
            S = S | {int(i)}
            cur = v(S)
            phi[i] += cur - prev
            prev = cur
    return phi / m


def main():
    c = pd.read_csv(ROOT / "results" / "e5_coalitions.csv", dtype={"banks": str}, keep_default_na=False)
    c = c[c.variant == "min20"].assign(val=lambda x: pd.to_numeric(x.final_round_auprc))
    rng = np.random.default_rng(0)
    dummy, mc = [], []
    for (al, sd), g in c.groupby(["alpha", "seed"]):
        val = {frozenset(int(x) for x in b.split("|")) if b else frozenset(): x
               for b, x in zip(g.banks, g.val)}
        v5 = val.__getitem__
        phi5 = shapley(list(range(N)), v5)

        # (a) ngân hàng 5 là người chơi vô dụng: v(S ∪ {5}) = v(S)
        phi6 = shapley(list(range(N + 1)), lambda S: val[frozenset(S) - {N}])
        total = val[frozenset(range(N))] - val[frozenset()]
        dummy.append({"alpha": al, "seed": sd, "shapley_dummy": phi6[N],
                      "max_change_others": max(abs(phi6[i] - phi5[i]) for i in range(N)),
                      "equal_split_dummy": total / (N + 1), "total": total})

        # (b) Monte Carlo so với chính xác
        exact = np.array([phi5[i] for i in range(N)])
        for m in M_GRID:
            err = [np.abs(shapley_mc(N, v5, m, rng) - exact) for _ in range(REPEATS)]
            err = np.array(err)
            mc.append({"alpha": al, "seed": sd, "m": m, "mean_abs_err": err.mean(),
                       "max_abs_err": err.max(), "rel_err_vs_mean_phi": err.mean() / exact.mean()})
    d = pd.DataFrame(dummy)
    d.to_csv(ROOT / "results" / "e5_appendix_dummy.csv", index=False)
    mcdf = pd.DataFrame(mc)
    mcdf.to_csv(ROOT / "results" / "e5_appendix_montecarlo.csv", index=False)

    print("(a) Người chơi vô dụng (5 seed mỗi alpha; 25 ô ngân hàng gốc × seed):")
    print(d.groupby("alpha").agg(shapley_dummy_max=("shapley_dummy", lambda x: x.abs().max()),
                                 doi_toi_da_cua_5_ngan_hang_con_lai=("max_change_others", "max"),
                                 chia_deu_cho_dummy=("equal_split_dummy", "mean")).round(6).to_string())
    print("\n(b) Monte Carlo: sai số tuyệt đối trung bình so với Shapley chính xác (AUPRC) và theo % phần trung bình")
    t = mcdf.groupby(["alpha", "m"]).agg(mean_abs_err=("mean_abs_err", "mean"),
                                         rel=("rel_err_vs_mean_phi", "mean")).reset_index()
    t["rel"] = (100 * t.rel).round(1).astype(str) + " %"
    t["mean_abs_err"] = t.mean_abs_err.round(4)
    print(t.pivot(index="m", columns="alpha", values="mean_abs_err").to_string())
    print(t.pivot(index="m", columns="alpha", values="rel").to_string())


if __name__ == "__main__":
    main()
