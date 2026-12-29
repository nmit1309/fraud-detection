"""Đợt 4: tỉ lệ lấy mẫu chung và trung bình các vòng cuối."""
import numpy as np
import pandas as pd
import pytest
import torch

import dp
from config import hashable, load_config, validate_run
from data import ROOT
from dp_avg import Averager
from fed import prepare, run_federated
from run_ext3 import dp_cfg, job, pick

RUN = load_config(ROOT / "configs" / "e1.yaml")["run"] | {"n_bootstrap": 10}
D = {"rounds": 3, "delta": 1e-6, "max_grad_norm": 3, "sample_rate": 0.1}
CFG = dp_cfg(RUN, D, 1, "min20", 97, 8, "sgd", 1)


def test_sample_rate_default_keeps_run_id():
    old = {k: v for k, v in CFG.items() if k != "sample_rate"}
    assert prepare(old)[2] == prepare(old | {"sample_rate": None})[2] != prepare(CFG)[2]
    assert "sample_rate" not in hashable(validate_run(old))


@pytest.mark.parametrize("bad", [{"sample_rate": 0}, {"sample_rate": 1.5},
                                 {"dp_mode": "off", "dp": False, "target_epsilon": None, "delta": None, "max_grad_norm": None}])
def test_sample_rate_rejected(bad):
    with pytest.raises(ValueError):
        validate_run(CFG | bad)


def test_run_and_average():
    """Accountant tính lại độc lập vẫn ≤ ε đích; trung bình khớp với cách tính trực tiếp."""
    seen = {}
    avg = Averager(3, 2)
    r = run_federated(CFG, update_hook=lambda rnd, s, loc: (seen.__setitem__(rnd - 1, {k: v.clone() for k, v in s.items()}),
                                                            avg(rnd, s, loc)))
    for b, plan in r["dp"]["plan"].items():
        assert plan["q"] == 0.1 and plan["steps"] == 30 and plan["batch"] == round(0.1 * plan["n"])
        eps = dp.recompute(r["dp"]["accountant_history"][b], 1e-6)
        assert eps <= 8 and eps == pytest.approx(r["dp"]["eps_history"][-5 + b]["eps"])
    a = avg.average(r["state"])
    for k, v in a.items():  # w_2 và w_3
        assert torch.allclose(v, (seen[2][k] + r["state"][k]) / 2, atol=1e-7)


def test_averager_checks_count():
    with pytest.raises(ValueError):
        Averager(3, 4)
    s = {"w": torch.ones(1)}
    with pytest.raises(RuntimeError):
        Averager(3, 3).average(s)
    assert torch.equal(Averager(3, 1).average(s)["w"], s["w"])


def test_pick_uses_val_only_and_order_on_ties():
    p = {"optimizers": [["adam", 0.1], ["sgd", 1]], "seeds": [1, 2]}
    t = pd.DataFrame([{"optimizer": o, "lr": lr, "seed": s, "val_last": v, "val_avg": w, "test_last": 1 - v, "test_avg": 0,
                       "base_rate_val": 0.01} for o, lr, v, w in (("adam", .1, .5, .7), ("sgd", 1, .7, .7)) for s in (1, 2)])
    best, val, collapsed = pick(t, p)
    assert best == ("adam", 0.1, "avg") and val == pytest.approx(.7) and not collapsed
    t.loc[1, "val_avg"] = np.nan
    with pytest.raises(SystemExit):
        pick(t[t.seed == 1], p)


def test_job_scores_last_and_average():
    """K = 1 thì trung bình chính là mô hình vòng cuối, nên hai cột phải trùng."""
    r = job(CFG, 1)
    assert r["val_avg"] == pytest.approx(r["val_last"], abs=1e-12)
    assert r["test_avg"] == pytest.approx(r["test_last"], abs=1e-12)
    assert r["eps_actual_max"] <= 8
