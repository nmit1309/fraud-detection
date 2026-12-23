"""Mốc MLP local bản chính (100 epoch cố định) và các hàm báo cáo đi kèm."""
import numpy as np
import pandas as pd
import pytest

import local_baseline as lb
from config import load_config
from data import ROOT
from models import _train_mlp
from report_fl_vs_local import holm


def test_fixed_epochs_ignores_val():
    """patience=None: chạy đủ số epoch, lấy epoch cuối, không theo dõi val."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 5)).astype("float32")
    y = (x[:, 0] > 1).astype("float32")
    _, m = _train_mlp(x, y, x[:50], y[:50], seed=0, epochs=7, lr=1e-3, batch=64, patience=None)
    assert m.epochs_run == 7 and m.best_epoch is None


def test_configs_main_and_sensitivity():
    for name, ep, variants in (("e1_local_ep100", 100, ["min20", "pure"]), ("e1_local_ep300", 300, ["min20"]),
                               ("e1_sparkov_local_ep100", 100, ["min20", "pure"]),
                               ("e1_sparkov_local_ep300", 300, ["min20"])):
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        assert cfg["experiment"] == name
        assert cfg["grid"]["settings"] == ["local"] and cfg["baselines"]["models"] == ["mlp"]
        assert cfg["baselines"]["mlp"] == {"epochs": ep, "lr": 0.001, "batch": 512, "patience": None}
        assert cfg["grid"]["variants"] == variants
        assert lb.path(cfg["run"].get("dataset", "ulb"), f"ep{ep}").name == f"{name}_runs.csv"
        assert load_config(ROOT / "configs" / f"{name}.yaml", smoke=True)["baselines"]["mlp"]["epochs"] == 2


def test_replace_local_mlp(tmp_path):
    cols = dict(setting="local", model="mlp", variant="min20", seed=0)
    e1 = pd.DataFrame([{**cols, "alpha": 1.0, "bank": b, "auprc": 0.001} for b in range(2)]
                      + [{**cols, "model": "xgboost", "alpha": 1.0, "bank": 0, "auprc": 0.7},
                         {**cols, "setting": "fedavg", "alpha": 1.0, "bank": np.nan, "auprc": 0.8}])
    new = pd.DataFrame([{**cols, "alpha": 1.0, "bank": b, "auprc": 0.6} for b in range(2)]
                       + [{**cols, "variant": "pure", "alpha": 1.0, "bank": 0, "auprc": 0.5}])
    new.to_csv(tmp_path / lb.FILES["ulb"]["ep100"], index=False)
    out = lb.replace_local_mlp(e1, "ulb", "ep100", res=tmp_path)
    loc = out[(out.setting == "local") & (out.model == "mlp")]
    assert sorted(loc.auprc) == [0.6, 0.6]            # thay hết, không lẫn bản cũ, không thêm variant khác
    assert len(out) == 4 and (out.model == "xgboost").sum() == 1


def test_runs_rejects_duplicates(tmp_path):
    row = dict(setting="local", model="mlp", variant="min20", seed=0, alpha=1.0, bank=0, auprc=0.5)
    pd.DataFrame([row, row]).to_csv(tmp_path / lb.FILES["ulb"]["ep100"], index=False)
    with pytest.raises(ValueError):
        lb.runs("ulb", "ep100", res=tmp_path)


def test_best_keeps_chosen_model(tmp_path):
    """Bản "best" giữ cả dòng MLP và XGBoost (model = mô hình được chọn); bản khác chỉ lấy MLP."""
    rows = [dict(setting="local", model=m, variant="min20", seed=0, alpha=1.0, bank=b, auprc=0.5)
            for b, m in enumerate(["mlp", "xgboost", "xgboost"])]
    pd.DataFrame(rows).to_csv(tmp_path / lb.FILES["ulb"]["best"], index=False)
    pd.DataFrame(rows).to_csv(tmp_path / lb.FILES["ulb"]["ep100"], index=False)
    assert len(lb.runs("ulb", "best", res=tmp_path)) == 3
    assert len(lb.runs("ulb", "ep100", res=tmp_path)) == 1


def test_e5_single(tmp_path):
    c = pd.DataFrame({"run_id": list("abcd"), "alpha": 1.0, "variant": "min20", "seed": 0,
                      "banks": ["", "0", "1", "0|1"], "final_round_auprc": [0.002, 0.7, 0.6, 0.8],
                      "val_auprc": 0.0})
    c.to_csv(tmp_path / "e5_coalitions.csv", index=False)
    s = lb.e5_single(tmp_path)
    assert s.bank.tolist() == [0, 1] and s.auprc.tolist() == [0.7, 0.6]


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])
