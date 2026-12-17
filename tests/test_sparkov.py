"""Dataset 2 (Sparkov): khoá config mới không đổi run_id ULB, đặc trưng cố định, test toàn cục."""
import numpy as np
import pandas as pd
import pytest

import sparkov
from config import OPTIONAL, config_hash, hashable, load_config, validate_run
from data import ROOT, check_output_name, dataset_of, features

E1 = ROOT / "configs" / "e1.yaml"
HAS_RAW = all((sparkov.RAW_DIR / f).exists() for f in sparkov.RAW_FILES)


def _run(**kw):
    return load_config(E1)["run"] | {"alpha": 1.0, "variant": "min20", "seed": 0} | kw


def test_new_keys_do_not_change_ulb_run_id():
    base = _run()
    with_defaults = base | {"dataset": "ulb", "global_test": "random"}
    assert OPTIONAL["dataset"] == "ulb" and OPTIONAL["global_test"] == "random"
    assert config_hash(hashable(validate_run(base))) == config_hash(hashable(validate_run(with_defaults)))
    assert config_hash(hashable(base)) == config_hash(hashable(with_defaults))  # baseline: cfg thô
    assert config_hash(hashable(_run(dataset="sparkov"))) != config_hash(hashable(base))


def test_config_guards():
    with pytest.raises(ValueError):
        validate_run(_run(dataset="paysim"))
    with pytest.raises(ValueError):
        validate_run(_run(global_test="card"))  # card chỉ cho sparkov
    validate_run(_run(dataset="sparkov", global_test="card"))
    assert dataset_of({}) == ("ulb", "random")
    check_output_name({}, "e1")
    check_output_name({"dataset": "sparkov"}, "e1_sparkov")
    with pytest.raises(ValueError):
        check_output_name({"dataset": "sparkov"}, "e1")


def test_haversine():
    # 1 độ kinh tuyến ở xích đạo = 2*pi*R/360
    assert sparkov.haversine_km(0, 0, 0, 1) == pytest.approx(2 * np.pi * 6371 / 360)
    assert sparkov.haversine_km(10, 20, 10, 20) == 0


def test_featurize_fixed_rowwise():
    raw = pd.DataFrame({
        "trans_date_trans_time": ["2019-01-07 06:00:00", "2020-06-03 18:30:00"],  # thứ Hai, thứ Tư
        "amt": [0.0, np.e ** 10 - 1], "dob": ["1959-05-01", "2000-01-01"],
        "lat": [0.0, 1.0], "long": [0.0, 2.0], "merch_lat": [0.0, 1.0], "merch_long": [1.0, 2.0],
        "city_pop": [0, 100], "gender": ["F", "M"], "category": ["travel", "home"], "Class": [0, 1]},
        index=[5, 9])
    f = sparkov.featurize(raw)
    assert list(f.columns) == sparkov.FEATURES + ["Class"] and len(sparkov.FEATURES) == 23
    assert list(f.index) == [5, 9]
    r0, r1 = f.loc[5], f.loc[9]
    assert r0.amt_log == 0 and r1.amt_log == pytest.approx(1)
    assert r0.hour_sin == pytest.approx(1) and r1.hour_cos == pytest.approx(np.cos(2 * np.pi * 18.5 / 24))
    assert r0.dow_sin == 0 and r0.dow_cos == 1
    assert r0.age == pytest.approx(0.60) and r1.age == pytest.approx(0.20)
    assert r0.dist == pytest.approx(2 * np.pi * 6371 / 360 / 500, rel=1e-5) and r1.dist == 0
    assert (r0.gender_m, r1.gender_m) == (0, 1)
    assert r0.cat_travel == 1 and r0.drop([c for c in f.columns if not c.startswith("cat_")]).sum() == 1
    # mỗi dòng không phụ thuộc dòng khác: không có thống kê dữ liệu
    pd.testing.assert_frame_equal(sparkov.featurize(raw.loc[[9]]), f.loc[[9]])
    x, y = features(f)
    assert x.shape == (2, 23) and list(y) == [0, 1]
    with pytest.raises(ValueError):
        sparkov.featurize(raw.assign(category=["travel", "crypto"]))


@pytest.mark.skipif(not HAS_RAW, reason="thiếu data/raw/sparkov/")
def test_saved_indices_reproduce():
    from data import resolve_test_index
    df, groups = sparkov.load_sparkov(), sparkov.card_groups()
    assert len(df) == sparkov.SUBSAMPLE_N and list(df.columns) == sparkov.FEATURES + ["Class"]
    raw_rate = 9651 / 1852394
    assert abs(df.Class.mean() - raw_rate) < 1e-5
    run = _run(dataset="sparkov")
    rand = resolve_test_index(run)              # dừng nếu khác file đã lưu
    card = resolve_test_index(run | {"global_test": "card"})
    assert np.array_equal(rand, np.load(sparkov.TEST_IDX_PATH))
    assert set(rand) <= set(df.index) and set(card) <= set(df.index)
    rest = df.index.difference(card)
    assert not set(groups.loc[card]) & set(groups.loc[rest])  # không thẻ nào ở cả hai phía


def test_min_legit_default_keeps_ulb_and_is_validated():
    assert OPTIONAL["min_legit"] == 0
    base = _run()
    assert config_hash(hashable(validate_run(base))) == config_hash(
        hashable(validate_run(base | {"min_legit": 0})))
    with pytest.raises(ValueError):
        validate_run(base | {"min_legit": -1})
    cfg = load_config(ROOT / "configs" / "e1_sparkov.yaml")["run"]
    assert cfg["dataset"] == "sparkov" and cfg["min_legit"] == 5000


@pytest.mark.skipif(not HAS_RAW, reason="thiếu data/raw/sparkov/")
def test_min_legit_caps_fraud_rate_at_alpha_01():
    from data import load_splits
    run = load_config(ROOT / "configs" / "e1_sparkov.yaml")["run"]
    for seed in (0, 1):  # hai seed suy biến khi min_legit = 0
        splits, _ = load_splits(run | {"alpha": 0.1, "variant": "min20", "seed": seed})
        for s in splits.values():
            assert (s["train"]["Class"] == 0).sum() > 0
            assert s["train"]["Class"].mean() <= 0.20
