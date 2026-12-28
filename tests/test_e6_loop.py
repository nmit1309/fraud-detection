"""E6, vòng lặp tham gia: luật rời liên minh trên trò chơi nhỏ tính tay được, và kết quả trong results/ khớp với E5, E6."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_e6_loop as L
from config import load_config

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LOCAL = {0: 0.50, 1: 0.60, 2: 0.69, 3: 0.72, 4: 0.81}


def size_value(S):
    return 0.55 + 0.05 * len(S)          # 5 ngân hàng: 0,80; 4: 0,75; 3: 0,70; 2: 0,65


def names(path):
    return [L.text(S) for S in path]


def test_unravels_step_by_step():
    # không chi phí: v(5) = 0,80 < 0,81 nên 4 rời; v(4) = 0,75 hơn mọi ngân hàng còn lại nên dừng
    assert names(L.simulate(size_value, LOCAL, 0.0)) == ["0|1|2|3|4", "0|1|2|3"]
    # chi phí 0,04: v - c = 0,76 -> 4 rời; 0,71 -> 3 rời; 0,66 -> 2 rời; 0,61 -> 0 và 1 ở lại
    assert names(L.simulate(size_value, LOCAL, 0.04)) == ["0|1|2|3|4", "0|1|2|3", "0|1|2", "0|1"]
    # chi phí 0,065: tới {0, 1} thì v - c = 0,585 < 0,60 -> 1 rời, còn một ngân hàng nên tan rã
    assert names(L.simulate(size_value, LOCAL, 0.065)) == ["0|1|2|3|4", "0|1|2|3", "0|1", "-"]


def test_threshold_and_order():
    assert L.simulate(size_value, LOCAL, 0.0, theta=-0.02) == [L.ALL]      # U của 4 là -0,01 > -0,02 nên 4 ở lại
    # chi phí 0,115: v(5) - c = 0,685. Cùng lúc thì 2, 3, 4 rời một lượt; lần lượt thì mỗi vòng một ngân hàng, U thấp nhất trước
    assert names(L.simulate(size_value, LOCAL, 0.115)) == ["0|1|2|3|4", "0|1", "-"]
    assert names(L.simulate(size_value, LOCAL, 0.115, order="sequential")) == ["0|1|2|3|4", "0|1|2|3", "0|1|2", "0|1", "-"]
    with pytest.raises(ValueError):
        L.simulate(size_value, LOCAL, 0.1, order="random")


def test_stable_coalitions():
    inner, both = L.stable_coalitions(size_value, LOCAL, 0.0)
    assert L.ALL not in inner                                              # 4 có U < 0
    assert frozenset({0, 1}) in inner and frozenset({0, 1}) not in both    # 2 đứng ngoài vẫn muốn vào: 0,70 > 0,69
    assert both == [frozenset({0, 1, 2, 3})]


# ---------------------------------------------------------------- kết quả đã ghi
def loop_csv(name):
    if not (RES / name).exists():
        pytest.skip(f"chưa có {name}")
    return pd.read_csv(RES / name)


def test_static_count_matches_e6():
    """Sau vòng thứ nhất, số ngân hàng ở lại phải bằng số cặp U > 0 của run_e6.py ở cùng (alpha, ε, dạng chi phí, k)."""
    s = loop_csv("e6_loop_summary.csv")
    s = s[s.part == "dp"]
    p = pd.read_csv(RES / "e6_participation.csv")
    n = {(r.alpha, r.eps, r.cost_form, r.k): r.n_join for r in p.itertuples()}
    for r in s.itertuples():
        for form in (L.COST if r.cost_form == L.ANY else [r.cost_form]):
            assert n[r.alpha, r.eps, form, r.k] == r.n_static, r


def test_loop_rows_are_consistent():
    d = loop_csv("e6_loop.csv")
    assert not d.duplicated(L.KEY + ["seed"]).any()
    sim = d[d.order == "simultaneous"]
    assert (sim.n_final <= sim.n_static).all()          # rời cùng lúc: sau vòng một chỉ có thể còn ít hơn
    assert (d.n_final != 1).all() and d.n_rounds.max() <= 4
    assert ((d.n_final == 0) == d.v_final.isna()).all()
    assert (d[d.n_final > 0].sum_U_final > d[d.n_final > 0].n_final * d[d.n_final > 0].theta - 1e-12).all()


def test_nodp_part_reproduces():
    d = loop_csv("e6_loop.csv")
    cfg = load_config(ROOT / "configs" / "e6_loop.yaml")
    new, _ = L.nodp_part(cfg, load_config(ROOT / "configs" / cfg["static"]))
    key = L.KEY + ["seed"]
    old = d[d.part == "nodp"].sort_values(key).reset_index(drop=True)
    new = new.sort_values(key).reset_index(drop=True)
    assert (old.path == new.path).all() and np.allclose(old.v_full, new.v_full)


def test_dp_part_reproduces_from_stored_runs():
    """Mô phỏng lại phần DP chỉ từ results/ (E3 v2 và e6_loop_runs.csv): không thiếu liên minh nào, đường đi không đổi."""
    d = loop_csv("e6_loop.csv")
    d = d[d.part == "dp"]
    if d.empty:
        pytest.skip("chưa chạy phần DP")
    cfg = load_config(ROOT / "configs" / "e6_loop.yaml")
    static = load_config(ROOT / "configs" / cfg["static"])
    L.pc.EPS_MAX = float(static["eps_cap"])
    val = L.DPValues(cfg, static, RES)
    assert {val.run_id(a, s, m, None) for a, s, m in val.full} == set(val.full_id.values())   # cùng config với E3 v2
    rows, need = L.dp_paths(cfg, static, val)
    assert not need
    key = L.KEY + ["seed"]
    a, b = (x.sort_values(key).reset_index(drop=True) for x in (d, pd.DataFrame(rows)))
    assert (a.path == b.path).all() and (a.n_final == b.n_final).all()
