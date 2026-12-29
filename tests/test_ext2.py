import numpy as np
import pytest
import xgboost as xgb
from sklearn.metrics import roc_auc_score

import lira
from fed_xgb import train_fed_xgb

PARAMS = dict(n_estimators=20, n_estimators_no_val=5, max_depth=3, learning_rate=0.3, subsample=1.0,
              colsample_bytree=1.0, early_stopping_rounds=50, n_jobs=1)


def test_masks_half_and_deterministic():
    w = lira.masks(1000, 8, 3, 1)
    assert (w.sum(0) == 4).all() and (w == lira.masks(1000, 8, 3, 1)).all()
    assert not (w == lira.masks(1000, 8, 3, 2)).all()
    with pytest.raises(ValueError):
        lira.masks(10, 3, 0, 0)


def test_lira_null_is_half_and_signal_detected():
    rng = np.random.default_rng(0)
    w = lira.masks(4000, 16, 0, 0)
    base = rng.normal(0, 5, 4000) + rng.normal(0, 1, (16, 4000))  # độ khó khác nhau từng mẫu
    null = np.mean([roc_auc_score(w[k], s) for k, s in enumerate(lira.scores(base, w))])
    sig = base + 1.0 * w
    hit = np.mean([roc_auc_score(w[k], s) for k, s in enumerate(lira.scores(sig, w))])
    loss = np.mean([roc_auc_score(w[k], sig[k]) for k in range(16)])
    assert abs(null - 0.5) < 0.01 and hit > 0.7 and hit > loss + 0.1


def data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4)).astype(np.float32)
    return x, (x[:, 0] + x[:, 1] + rng.normal(size=n) > 1.5).astype(np.int64)


def test_fed_xgb_one_bank_equals_plain_boosting():
    x, y = data()
    xv, yv = data(500, 1)
    r = train_fed_xgb({0: (x, y)}, {"val": xv}, {**PARAMS, "y_val": yv}, 0)
    p = y.mean()
    d = xgb.DMatrix(x, label=y, base_margin=np.full(len(y), np.log(p / (1 - p))))
    b = xgb.train({"objective": "binary:logistic", "eta": .3, "max_depth": 3, "nthread": 1}, d, 20)
    want = b.predict(xgb.DMatrix(xv, base_margin=np.full(len(yv), np.log(p / (1 - p)))), output_margin=True)
    assert np.allclose(r["last"]["val"], want, atol=1e-3)


def test_fed_xgb_best_round_matches_history():
    x, y = data()
    xv, yv = data(500, 1)
    r = train_fed_xgb({0: (x[:700], y[:700]), 1: (x[700:], y[700:])}, {"val": xv},
                      {**PARAMS, "y_val": yv, "early_stopping_rounds": 3}, 0)
    h = r["history"]
    assert len(h) == 20 and h[r["best_round"] - 1] == max(h[:r["stop_round"]])
    assert r["stop_round"] == 20 or r["stop_round"] - r["best_round"] == 3


def test_observer_does_not_change_training_and_matches_definition(run_cfg):
    from fed import bank_data, prepare, run_federated
    from fl_attack import Observer
    cfg = {**run_cfg, "rounds": 2, "n_bootstrap": 5}
    data = {b: (x[:50], y[:50]) for b, (x, y) in bank_data(prepare(cfg)[0])[0].items()}
    obs, log = Observer(data), []

    def hook(rnd, state, locals_):
        log.append((state, locals_))
        obs(rnd, state, locals_)

    a, b = run_federated(cfg), run_federated(cfg, update_hook=hook)
    assert all((a["state"][k] == b["state"][k]).all() for k in a["state"])
    s, bank = obs.scores(b["state"]), min(data)
    m = lambda w: obs.margin(w, bank)
    want = sum(m(loc[bank]) - m(g) for g, loc in log)
    assert np.allclose(s["server"][bank], want)
    assert np.allclose(s["participant"][bank], (m(log[1][0]) + m(b["state"])) / 2)
