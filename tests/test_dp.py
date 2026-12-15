"""DP-SGD mức mẫu (dp.py, fed.local_train_dp): cấu hình, kế toán epsilon, tương đương với no-DP.

Các mục a–e theo đặc tả DP-1; bảng in ra và đo thời gian (f) nằm trong src/check_dp.py.
"""
import math
from pathlib import Path

import pandas as pd
import pytest
import torch
from opacus import GradSampleModule
from opacus.accountants import RDPAccountant
from opacus.optimizers import DPOptimizer
from torch import nn

import dp

from fed import bank_data, prepare, run_federated
from models import MLP

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [8, 4, 2, 1, 0.5]
DELTA = 1e-5


@pytest.fixture
def dp_cfg(run_cfg):
    return {**run_cfg, "dp": True, "dp_mode": "dp", "max_grad_norm": 1.0, "delta": DELTA}


@pytest.fixture
def n_train(run_cfg):
    return {b: len(y) for b, (_, y) in bank_data(prepare(run_cfg)[0])[0].items()}


# ---------- config ----------

def test_dp_mode_keeps_old_run_id(run_cfg):
    """dp_mode=off (mặc định) không đổi run_id: trùng run_id FedAvg của E1 trong e1_runs.csv."""
    from config import load_config
    full = load_config(ROOT / "configs" / "e1.yaml")["run"] | {"alpha": 1, "variant": "min20", "seed": 0}
    e1 = pd.read_csv(ROOT / "results" / "e1_runs.csv")
    old = e1[(e1.setting == "fedavg") & (e1.alpha == 1) & (e1.variant == "min20") & (e1.seed == 0)]
    for cfg in (full, full | {"dp_mode": "off"}, {k: v for k, v in full.items() if k != "dp"}):
        assert prepare(cfg)[2] == old.run_id.item()


def test_dp_config_rules(run_cfg, dp_cfg):
    with pytest.raises(ValueError, match="mâu thuẫn"):
        prepare({**run_cfg, "dp": True, "dp_mode": "off"})
    with pytest.raises(ValueError, match="mâu thuẫn"):
        prepare({**dp_cfg, "dp": False, "target_epsilon": 4})
    with pytest.raises(ValueError, match="ngoặc kép"):
        prepare({**run_cfg, "dp_mode": False})
    legacy = {k: v for k, v in dp_cfg.items() if k != "dp_mode"} | {"target_epsilon": 4}
    assert prepare(legacy)[0]["dp_mode"] == "dp"          # chỉ có dp: true cũ
    assert prepare({**dp_cfg, "target_epsilon": 4})[0]["dp"] is True
    with pytest.raises(ValueError, match="dp_mode=off"):    # off mà có tham số DP
        prepare({**run_cfg, "max_grad_norm": 1.0})
    with pytest.raises(ValueError, match="đúng một"):
        prepare({**dp_cfg, "target_epsilon": 4, "noise_multiplier": 1.0})
    with pytest.raises(ValueError, match="list dài 5"):
        prepare({**dp_cfg, "target_epsilon": [4, 4]})
    with pytest.raises(ValueError, match="clip_only"):
        prepare({**run_cfg, "dp_mode": "clip_only", "max_grad_norm": 1.0, "target_epsilon": 4})
    with pytest.raises(NotImplementedError):
        prepare({**dp_cfg, "target_epsilon": 4, "strategy": "fedprox", "mu": 0.01})


def test_delta_must_be_below_one_over_n(dp_cfg, n_train):
    with pytest.raises(AssertionError, match="1/n_i"):
        dp.plan({**prepare({**dp_cfg, "target_epsilon": 4})[0], "delta": 1e-3}, n_train)


# ---------- a, c, e: kế toán với đúng số vòng của E1 (100), không train ----------

def full_accounting(cfg, n_train, reset_each_round=False):
    """Mô phỏng accountant như run_federated: mỗi vòng ghi local_epochs*round(1/q) bước."""
    out = {}
    for b, p in dp.plan(cfg, n_train).items():
        acc = RDPAccountant()
        for _ in range(cfg["rounds"]):
            if reset_each_round:  # BẪY: tạo accountant/PrivacyEngine mới mỗi vòng
                acc = RDPAccountant()
            dp.account(acc, p["sigma"], p["q"], cfg["local_epochs"] * p["steps_per_epoch"])
        out[b] = p | {"eps": dp.epsilon(acc, cfg["delta"]), "history": acc.history}
    return out


@pytest.mark.parametrize("target", TARGETS)
def test_a_eps_hits_target_after_last_round(dp_cfg, n_train, target):
    cfg = prepare({**dp_cfg, "target_epsilon": target, "rounds": 100})[0]
    for b, r in full_accounting(cfg, n_train).items():
        assert 0.95 * target <= r["eps"] <= target, (b, r["eps"])
        assert r["history"] == [(r["sigma"], r["q"], r["steps"])]   # một accountant, T bước


def test_c_independent_recompute_rdp_and_prv(dp_cfg, n_train):
    cfg = prepare({**dp_cfg, "target_epsilon": 4, "rounds": 100})[0]
    for b, r in full_accounting(cfg, n_train).items():
        hist = [(r["sigma"], r["q"], r["steps"])]
        assert dp.recompute(hist, DELTA, "rdp") == pytest.approx(r["eps"], rel=1e-12)
        prv = dp.recompute(hist, DELTA, "prv")
        assert 0.85 * r["eps"] <= prv <= r["eps"], (b, prv, r["eps"])  # PRV chặt hơn RDP


def test_e_reset_each_round_undercounts(dp_cfg, n_train):
    """Bẫy là thật: reset accountant mỗi vòng chỉ đếm 1 vòng, epsilon báo ra thấp hơn nhiều."""
    cfg = prepare({**dp_cfg, "target_epsilon": 4, "rounds": 100})[0]
    right, wrong = full_accounting(cfg, n_train), full_accounting(cfg, n_train, reset_each_round=True)
    for b in right:
        assert right[b]["eps"] >= 0.95 * 4
        assert wrong[b]["eps"] < 0.25 * right[b]["eps"], (b, wrong[b]["eps"], right[b]["eps"])


# ---------- a, b, c qua run_federated (train thật, ít vòng) ----------

def test_run_federated_dp_end_to_end(dp_cfg):
    """Mỗi ngân hàng một target (list theo bank_id): eps vòng cuối trong [0.95, 1] x target,
    tăng ngặt theo vòng, khớp tính lại độc lập; eps_actual_max = max_i eps_i."""
    res = run_federated({**dp_cfg, "rounds": 3, "target_epsilon": TARGETS})
    eps = {b["bank_id"]: b["eps_actual"] for b in res["per_bank"]}
    for b in res["per_bank"]:
        t = TARGETS[b["bank_id"]]
        assert b["dp_mode"] == "dp" and b["target_epsilon"] == t
        assert 0.95 * t <= b["eps_actual"] <= t
        hist = res["dp"]["accountant_history"][b["bank_id"]]
        assert hist == [(b["noise_multiplier"], b["sample_rate"], b["dp_steps"])]
        assert dp.recompute(hist, DELTA) == pytest.approx(b["eps_actual"], rel=1e-12)
        by_round = [h["eps"] for h in res["dp"]["eps_history"] if h["bank_id"] == b["bank_id"]]
        assert len(by_round) == 3 and all(x < y for x, y in zip(by_round, by_round[1:]))
        assert by_round[-1] == b["eps_actual"]
    assert res["row"]["eps_actual_max"] == max(eps.values())
    assert res["row"]["dp"] is True and res["row"]["target_epsilon"] == "8 4 2 1 0.5"


def test_fixed_noise_multiplier_only_reports_eps(dp_cfg):
    res = run_federated({**dp_cfg, "rounds": 1, "client_ids": [3], "noise_multiplier": 2.0})
    b3 = res["per_bank"][3]
    assert b3["noise_multiplier"] == 2.0 and math.isnan(b3["target_epsilon"]) and b3["eps_actual"] > 0
    assert all(math.isnan(b["eps_actual"]) for b in res["per_bank"] if b["bank_id"] != 3)
    assert res["row"]["eps_actual_max"] == b3["eps_actual"]


# ---------- d: off trùng E1, clip_only với C rất lớn gần off ----------

def test_d_off_matches_e1_history(run_cfg):
    """3 vòng đầu của dp_mode=off phải trùng log E1 (100 vòng) tới 1e-6."""
    e1 = pd.read_csv(ROOT / "results" / "e1_history.csv")
    e1 = e1[e1.run_id == "fedavg_mlp_a1_min20_s0_bcb3243a"].set_index("round")
    res = run_federated({**run_cfg, "rounds": 3, "dp_mode": "off"})
    for h in res["history"]:
        for k in ("val_auprc", "test_auprc"):
            assert abs(h[k] - e1.loc[h["round"], k]) < 1e-6
    assert res["dp"]["plan"] == {} and math.isnan(res["row"]["eps_actual_max"])


def test_d_dp_optimizer_without_noise_or_clipping_equals_adam():
    """Cùng một batch: DPOptimizer(sigma=0, C rất lớn) bước giống hệt Adam thường."""
    torch.manual_seed(0)
    x, y = torch.randn(64, 30), (torch.rand(64) < 0.2).float()
    a, b = MLP(30), MLP(30)
    b.load_state_dict(a.state_dict())
    opt_a = torch.optim.Adam(a.parameters(), lr=1e-3)
    gb = GradSampleModule(b, loss_reduction="mean")
    opt_b = DPOptimizer(torch.optim.Adam(gb.parameters(), lr=1e-3), noise_multiplier=0.0,
                        max_grad_norm=1e9, expected_batch_size=64, loss_reduction="mean")
    loss = nn.BCEWithLogitsLoss()
    for _ in range(3):
        opt_a.zero_grad(); loss(a(x), y).backward(); opt_a.step()
        opt_b.zero_grad(); loss(gb(x), y).backward(); opt_b.step()
    for k, v in a.state_dict().items():
        assert (v - b.state_dict()[k]).abs().max().item() < 1e-6


def test_d_clip_only_huge_C_close_to_off(run_cfg):
    off = run_federated({**run_cfg, "rounds": 2})
    clip = run_federated({**run_cfg, "rounds": 2, "dp_mode": "clip_only", "max_grad_norm": 1e6})
    # khác nhau chỉ vì Poisson sampling thay cho shuffle
    assert abs(off["row"]["auprc"] - clip["row"]["auprc"]) < 0.03
    assert math.isinf(clip["row"]["eps_actual_max"]) and clip["row"]["dp"] is False
    assert all(b["noise_multiplier"] == 0 for b in clip["per_bank"])


# ---------- engine flower: accountant ở cấp simulation ----------

def test_dp_flower_equals_loop(dp_cfg):
    pytest.importorskip("ray")
    cfg = {**dp_cfg, "rounds": 2, "target_epsilon": 4}
    loop, flower = (run_federated({**cfg, "engine": e}) for e in ("loop", "flower"))
    weights = [(loop["state"][k] - flower["state"][k]).abs().max().item() for k in loop["state"]]
    assert max(weights) < 1e-4
    assert loop["dp"]["accountant_history"] == flower["dp"]["accountant_history"]
    assert [h["eps"] for h in loop["dp"]["eps_history"]] == [h["eps"] for h in flower["dp"]["eps_history"]]
