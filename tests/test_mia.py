import math

import numpy as np
import torch

import mia


def test_balanced_sample_per_label():
    rng = np.random.default_rng(0)
    ytr = (rng.random(5000) < 0.01).astype(int)
    yte = (rng.random(800) < 0.02).astype(int)
    itr, ite = mia.balanced_sample(ytr, yte, seed=3, bank=1)
    for c in (0, 1):
        n = min((ytr == c).sum(), (yte == c).sum())
        assert (ytr[itr] == c).sum() == n == (yte[ite] == c).sum()
    assert len(set(itr)) == len(itr) and len(set(ite)) == len(ite)
    again = mia.balanced_sample(ytr, yte, seed=3, bank=1)
    assert (again[0] == itr).all() and (again[1] == ite).all()  # có seed: tái tạo được


def test_margin_ranks_like_minus_loss_and_no_underflow():
    m = np.array([-800.0, -3.0, 0.0, 2.0, 50.0, 800.0])
    loss = mia.loss_from_margin(m)
    bce = np.where(m > -30, np.log1p(np.exp(-np.maximum(m, -30))), -m)
    assert np.allclose(loss, bce)
    assert (np.diff(loss) <= 0).all()  # loss giảm theo margin: xếp hạng −loss = xếp hạng margin
    assert loss[-1] == 0.0  # loss tràn dưới nhưng margin vẫn phân biệt được


def test_per_sample_loss_matches_torch_bce():
    torch.manual_seed(0)
    net = mia.MLP(4)
    model = mia.load_model(net.state_dict(), 4)
    x = np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)
    y = (np.arange(50) % 3 == 0).astype(int)
    ref = torch.nn.functional.binary_cross_entropy_with_logits(
        net.double()(torch.as_tensor(x, dtype=torch.float64)), torch.as_tensor(y, dtype=torch.float64),
        reduction="none").detach().numpy()
    assert np.allclose(mia.per_sample_loss(model, x, y), ref)


def test_calibrated_same_as_loss_within_label():
    rng = np.random.default_rng(1)
    margin = rng.normal(size=400)
    y = np.zeros(400, int)
    member = (rng.random(400) < 0.5).astype(int)
    a = mia.attack_metrics(member, margin)["auc"]
    b = mia.attack_metrics(member, mia.calibrated_score(margin, y))["auc"]
    assert math.isclose(a, b)


def test_attack_metrics_perfect_and_random():
    member = np.r_[np.ones(2000), np.zeros(2000)]
    perfect = mia.attack_metrics(member, member + 0.0)
    assert perfect["auc"] == 1.0 and perfect["advantage"] == 1.0
    assert perfect["tpr_at_fpr_0.01"] == 1.0 and perfect["tpr_at_fpr_0.001"] == 1.0
    rnd = mia.attack_metrics(member, np.random.default_rng(0).random(4000))
    assert abs(rnd["auc"] - 0.5) < 0.03
    small = mia.attack_metrics(np.r_[np.ones(50), np.zeros(50)], np.arange(100.0))
    assert math.isnan(small["tpr_at_fpr_0.01"])  # 50 không thành viên: không đủ cho FPR 1 %


def test_dp_bound_check():
    member = np.r_[np.ones(5000), np.zeros(5000)]
    # tấn công hoàn hảo vi phạm cận eps = 1 một cách có ý nghĩa
    assert mia.attack_metrics(member, member + 0.0, eps=1.0, delta=1e-6)["bound_violation"]
    # tấn công ngẫu nhiên: có thể có điểm thô vượt cận (ở FPR ~ 0) nhưng không vi phạm có ý nghĩa
    r = mia.attack_metrics(member, np.random.default_rng(0).random(10000), eps=0.5, delta=1e-6)
    assert not r["bound_violation"] and r["eps_lb"] < 0.5
    # không có eps hữu hạn: không kiểm tra
    assert mia.attack_metrics(member, member + 0.0, eps=math.inf)["bound_violation"] is False


def test_cp_bounds():
    lo, hi = mia.cp_bounds(np.array([0, 5, 10]), np.array([10, 10, 10]))
    assert lo[0] == 0.0 and hi[2] == 1.0
    assert 0 < lo[1] < 0.5 < hi[1] < 1
