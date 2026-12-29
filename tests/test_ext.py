import numpy as np
import pandas as pd
import pytest

from canary import plant
from fed import run_federated
from run_ext import pick_mu


def toy():
    rng = np.random.default_rng(0)
    return {b: (rng.normal(size=(500, 4)).astype(np.float32), (np.arange(500) < 20).astype(np.int64))
            for b in range(2)}


def test_plant_members_kept_nonmembers_removed():
    train = toy()
    before = {b: (x.copy(), y.copy()) for b, (x, y) in train.items()}
    new, can = plant(train, 30, 40, seed=1)
    for b in train:
        assert (train[b][0] == before[b][0]).all() and (train[b][1] == before[b][1]).all()  # cache không bị sửa
        rows = {tuple(r): y for r, y in zip(new[b][0], new[b][1])}
        assert len(new[b][1]) == 460 and new[b][1].sum() == 20 + 30
        assert all(rows[tuple(r)] == 1 for r in can[b][0])      # thành viên: trong train, nhãn lật
        assert all(tuple(r) not in rows for r in can[b][1])     # không thành viên: không còn trong train
    again = plant(train, 30, 40, seed=1)[1]
    assert (again[0][0] == can[0][0]).all()
    assert not (plant(train, 30, 40, seed=2)[1][0][0] == can[0][0]).all()


def test_train_hook_identity_keeps_result(run_cfg):
    cfg = {**run_cfg, "rounds": 1, "n_bootstrap": 5}
    a, b = run_federated(cfg), run_federated(cfg, train_hook=lambda t: dict(t))
    assert a["row"]["auprc"] == b["row"]["auprc"] and a["row"]["run_id"] == b["row"]["run_id"]
    with pytest.raises(ValueError):
        run_federated({**cfg, "engine": "flower"}, train_hook=lambda t: t)


def test_pick_mu_mean_over_seeds_and_tie():
    d = pd.DataFrame({"mu": [.1, .1, .01, .01, 1, 1], "final_val_auprc": [.9, .1, .6, .6, .6, .6]})
    assert pick_mu(d) == .01
