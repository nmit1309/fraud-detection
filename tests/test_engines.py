"""flower và loop phải cho cùng kết quả (1 seed, 5 vòng). Chạy riêng được: pytest tests/test_engines.py"""
import pytest

from fed import run_federated


def test_flower_equals_loop(run_cfg):
    pytest.importorskip("ray")
    loop, flower = (run_federated({**run_cfg, "rounds": 5, "engine": e}) for e in ("loop", "flower"))
    diffs = [abs(a[k] - b[k]) for a, b in zip(loop["history"], flower["history"])
             for k in ("val_auprc", "test_auprc")]
    weights = [(loop["state"][k] - flower["state"][k]).abs().max().item() for k in loop["state"]]
    print(f"max AUPRC diff {max(diffs):.2e}, max weight diff {max(weights):.2e}")
    assert len(diffs) == 12
    assert max(diffs) < 1e-4 and max(weights) < 1e-4


def test_flower_equals_loop_fedprox(run_cfg):
    pytest.importorskip("ray")
    cfg = {**run_cfg, "rounds": 3, "strategy": "fedprox", "mu": 0.1}
    loop, flower = (run_federated({**cfg, "engine": e}) for e in ("loop", "flower"))
    weights = [(loop["state"][k] - flower["state"][k]).abs().max().item() for k in loop["state"]]
    assert max(weights) < 1e-4
    assert max(abs(a["drift"] - b["drift"]) for a, b in zip(loop["drift"], flower["drift"])) < 1e-4


def test_flower_equals_loop_uniform(run_cfg):
    pytest.importorskip("ray")
    cfg = {**run_cfg, "rounds": 3, "weighting": "uniform"}
    loop, flower = (run_federated({**cfg, "engine": e}) for e in ("loop", "flower"))
    weights = [(loop["state"][k] - flower["state"][k]).abs().max().item() for k in loop["state"]]
    assert max(weights) < 1e-4
