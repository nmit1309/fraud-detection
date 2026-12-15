"""E2: bootstrap cặp, độ lệch client, FedProx và trọng số tổng hợp."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from fed import run_federated
from metrics import bootstrap_auprc_diff


def test_paired_bootstrap_matches_sklearn(monkeypatch):
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.1).astype(int)
    pa = np.round(rng.random(400) + y * 0.4, 1)  # nhiều điểm bằng nhau
    pb = rng.random(400)

    class Identity:  # mỗi mẫu đúng một lần -> phải bằng hiệu AUPRC thường
        def integers(self, n, size):
            return np.arange(size)
    monkeypatch.setattr(np.random, "default_rng", lambda s: Identity())
    lo, hi = bootstrap_auprc_diff(y, pa, pb, 3, 0)
    want = average_precision_score(y, pa) - average_precision_score(y, pb)
    assert lo == pytest.approx(want) == pytest.approx(hi)


def test_drift_logged_every_round(run_cfg):
    res = run_federated({**run_cfg, "rounds": 2})
    assert [d["round"] for d in res["drift"]] == [1, 2]
    assert all(d["drift"] > 0 for d in res["drift"])
