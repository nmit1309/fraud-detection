"""E6, vòng lặp tham gia với cấu hình DP v3: cùng config với ext3, cùng mốc local với v2, và mô phỏng lại được từ results/."""
import numpy as np
import pandas as pd
import pytest

import run_e6_loop as L
import run_e6_loop_v3 as V
from config import load_config
from data import ROOT

CFG = load_config(ROOT / "configs" / "e6_loop_v3.yaml")
STATIC = load_config(ROOT / "configs" / CFG["static"])


@pytest.fixture(scope="module")
def val():
    L.pc.EPS_MAX = float(STATIC["eps_cap"])
    return V.V3Values(load_config(ROOT / "configs" / CFG["dp_source"]), V.RES)


def stored(name):
    if not (V.RES / name).exists():
        pytest.skip(f"chưa có {name}")
    return pd.read_csv(V.RES / name)


def test_full_coalition_is_the_ext3_config(val):
    """Cả 5 ngân hàng: đúng run_id trong ext3_dp_runs.csv. Liên minh con chỉ khác client_ids và n_bootstrap."""
    assert len(val.full_id) == 60 and all(val.run_id(a, s, m, None) == i for (a, s, m), i in val.full_id.items())
    full, part = val.config(0.1, 1, "4"), val.config(0.1, 1, "4", frozenset({3, 0}))
    assert {k for k in part if full.get(k) != part[k]} == {"client_ids", "n_bootstrap"} and part["client_ids"] == [0, 3]


def test_local_baseline_is_the_one_of_v2():
    mine, v2 = V.local_mlp(), L.local_table(L.MAIN)
    assert len(v2) == 15 and all(mine[k] == v2[k] for k in v2)


def test_v2_loop_keeps_its_no_dp_rows():
    """Khoá no_dp chỉ tắt dòng ε = ∞ ở v3; e6_loop.yaml vẫn có dòng đó."""
    modes = lambda c: {m for _, _, m, *_ in L.dp_cells(c, STATIC, None)}
    assert modes(load_config(ROOT / "configs" / "e6_loop.yaml")) == {"0.5", "1", "2", "4", "8", L.NO_DP}
    assert modes(CFG) == {"8", "4", "2"}


def test_loop_reproduces_from_stored_runs(val):
    """Mô phỏng lại chỉ từ results/: không thiếu liên minh nào, đường đi và bảng cộng không đổi."""
    d = stored("e6_loop_v3.csv")
    rows, need = L.dp_paths(CFG, STATIC, val)
    assert not need
    new, key = pd.DataFrame(rows).assign(part="dp_v3"), L.KEY + ["seed"]
    a, b = (x.sort_values(key).reset_index(drop=True) for x in (d, new))
    assert len(a) == len(b) == 2 * 10 * 3 * 3 * 6 and not a.duplicated(key).any()
    assert (a.path == b.path).all() and np.allclose(a.v_full, b.v_full) and (a.n_final != 1).all()
    s = stored("e6_loop_v3_summary.csv")
    pd.testing.assert_frame_equal(s, V.summarize(d), check_dtype=False)
    assert set(s.seeds) == {"0-4", "5-9", "0-9"} and (s.n_final <= s.n_static).all()


def test_share_of_fraud_cases_kept():
    """fraud_kept tính từ các lần chạy local; số ca gian lận do chính lần train liên minh con ghi lại phải cho cùng tỉ lệ."""
    ex, runs = stored("e6_loop_v3_exits.csv"), stored("e6_loop_v3_runs.csv")
    n = {(a, s, S.replace(" ", "|")): f for a, s, S, f in zip(runs.alpha, runs.seed, runs.client_ids, runs.n_fraud_train)}
    ex = ex[ex["from"] == "0|1|2|3|4"]
    total = np.array([n[a, s, S] for a, s, S in zip(ex.alpha, ex.seed, ex["to"])]) / ex.fraud_kept   # của cả 5 ngân hàng
    assert len(ex) > 50 and np.allclose(total, total.round()) and (total.round().groupby([ex.alpha, ex.seed]).nunique() == 1).all()
    assert ex.rows_kept.between(0, 1, inclusive="neither").all()


def test_two_machines_agree():
    """v(cả 5) train trên máy của ext3, liên minh con trên máy khác: vài ô chạy lại phải trùng."""
    c = stored("e6_loop_v3_repro_check.csv")
    assert len(c) == len(CFG["check"]) and c["diff"].abs().max() < 1e-6
