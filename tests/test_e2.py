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


def test_fedprox_mu0_equals_fedavg(run_cfg):
    cfg = {**run_cfg, "rounds": 3}
    avg = run_federated(cfg)
    prox = run_federated({**cfg, "strategy": "fedprox", "mu": 0.0})
    diffs = [abs(a[k] - b[k]) for a, b in zip(avg["history"], prox["history"])
             for k in ("val_auprc", "test_auprc")]
    weights = [(avg["state"][k] - prox["state"][k]).abs().max().item() for k in avg["state"]]
    assert max(diffs) < 1e-6 and max(weights) < 1e-6
    assert prox["row"]["setting"] == prox["row"]["strategy"] == "fedprox"


def test_fedprox_mu_changes_and_shrinks_drift(run_cfg):
    cfg = {**run_cfg, "rounds": 2}
    avg = run_federated(cfg)
    prox = run_federated({**cfg, "strategy": "fedprox", "mu": 10.0})
    assert prox["row"]["auprc"] != avg["row"]["auprc"]
    assert prox["drift"][0]["drift"] < avg["drift"][0]["drift"]


def test_mu_rules(run_cfg):
    with pytest.raises(ValueError):
        run_federated({**run_cfg, "mu": 0.1})  # fedavg không nhận mu
    with pytest.raises(ValueError):
        run_federated({**run_cfg, "strategy": "fedprox", "mu": -1})


def test_default_weighting_keeps_e1_run_id(run_cfg):
    a = run_federated({**run_cfg, "rounds": 1})
    b = run_federated({**run_cfg, "rounds": 1, "weighting": "samples"})
    assert a["row"]["run_id"] == b["row"]["run_id"] and a["row"]["auprc"] == b["row"]["auprc"]


def test_uniform_weighting(run_cfg):
    cfg = {**run_cfg, "rounds": 2}
    uni = run_federated({**cfg, "weighting": "uniform"})
    assert uni["row"]["setting"] == "fedavg_uniform" and uni["row"]["strategy"] == "fedavg"
    assert uni["row"]["auprc"] != run_federated(cfg)["row"]["auprc"]
    one = [run_federated({**cfg, "client_ids": [2], "weighting": w})["state"]
           for w in ("samples", "uniform")]
    assert all((one[0][k] == one[1][k]).all() for k in one[0])  # 1 ngân hàng: như nhau
    with pytest.raises(ValueError):
        run_federated({**cfg, "weighting": "equal"})
