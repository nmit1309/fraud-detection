import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from data import global_test_index, load_splits, load_ulb
from fed import run_federated
from metrics import bank_row, bootstrap_auprc


def test_global_test_fixed_and_disjoint(run_cfg):
    df = load_ulb()
    ref = None
    for alpha, variant, seed in [(100.0, "min20", 0), (1.0, "pure", 1), (0.1, "min20", 4)]:
        splits, test = load_splits({**run_cfg, "alpha": alpha, "variant": variant, "seed": seed})
        ids = np.concatenate([d.index for s in splits.values() for d in s.values()])
        assert len(np.unique(ids)) == len(ids)
        assert not set(ids) & set(test.index)
        assert len(ids) + len(test) == len(df)
        ref = test.index if ref is None else ref
        assert ref.equals(test.index)


def test_changed_split_seed_is_refused(run_cfg):
    with pytest.raises(RuntimeError):
        global_test_index(load_ulb(), run_cfg["split_seed"] + 1, run_cfg["global_test_frac"])


def test_bootstrap_matches_sklearn(monkeypatch):
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    p = np.round(rng.random(500) + y * 0.3, 1)  # nhiều điểm bằng nhau

    class Identity:  # mỗi mẫu được lấy đúng một lần -> phải trùng AUPRC thường
        def integers(self, n, size):
            return np.arange(size)
    monkeypatch.setattr(np.random, "default_rng", lambda s: Identity())
    lo, hi = bootstrap_auprc(y, p, 3, 0)
    assert lo == pytest.approx(average_precision_score(y, p)) == pytest.approx(hi)


def test_bank_without_fraud_is_nan_with_warning():
    with pytest.warns(UserWarning, match="không có gian lận"):
        row = bank_row("r", 0, np.zeros(5), np.zeros(5), np.zeros(5), 10, 0)
    assert np.isnan(row["auprc"]) and row["n_fraud_test"] == 0


def test_subset_empty_and_repeatable(run_cfg):
    cfg = {**run_cfg, "rounds": 1}
    a, b = (run_federated({**cfg, "client_ids": [4, 1]}) for _ in range(2))
    assert a["row"]["auprc"] == b["row"]["auprc"]
    assert all((a["state"][k] == b["state"][k]).all() for k in a["state"])
    assert a["row"]["client_ids"] == "1 4" and len(a["per_bank"]) == 5
    empty = run_federated({**cfg, "client_ids": []})["row"]
    assert empty["auprc"] == pytest.approx(0.00167, abs=1e-4)


def test_unsupported_config_is_refused(run_cfg):
    with pytest.raises(ValueError):  # dp=true thiếu max_grad_norm/delta/epsilon (xem test_dp.py)
        run_federated({**run_cfg, "dp": True})
    with pytest.raises(ValueError):
        run_federated({**run_cfg, "client_ids": [5]})
    with pytest.raises(ValueError):
        run_federated({**run_cfg, "lrr": 1})
