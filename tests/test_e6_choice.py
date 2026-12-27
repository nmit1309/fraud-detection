"""E6: lựa chọn từng cặp (e6_choice_pairs*.csv) khớp số đếm của e6_best_choice*.csv, và mỗi
(alpha, dạng chi phí, k) có đúng 25 cặp (ngân hàng, seed), mỗi cặp một dòng."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from run_e6 import BASELINES

RES = Path(__file__).resolve().parents[1] / "results"
CELL = ["alpha", "cost_form", "k"]


@pytest.mark.parametrize("suffix", list(BASELINES.values()))
def test_choice_pairs_match_best_choice(suffix):
    pairs, best = RES / f"e6_choice_pairs{suffix}.csv", RES / f"e6_best_choice{suffix}.csv"
    if not (pairs.exists() and best.exists()):
        pytest.skip("chưa chạy run_e6.py cho mốc này")
    c, b = pd.read_csv(pairs), pd.read_csv(best).set_index(CELL)
    assert not c.duplicated(CELL + ["seed", "bank_id"]).any()
    assert (c.groupby(CELL).size() == 25).all()
    assert (c.participate == (c.U > 0)).all()
    j = c[c.participate]
    assert (j.groupby(CELL).size().reindex(b.index, fill_value=0) == b.n_join).all()
    for col in [x for x in b.columns if x.startswith("n_eps_")]:
        e = np.inf if col == "n_eps_inf" else float(col.removeprefix("n_eps_"))
        n = j[np.isclose(j.eps, e) if np.isfinite(e) else np.isinf(j.eps)].groupby(CELL).size()
        assert (n.reindex(b.index, fill_value=0) == b[col]).all(), col
