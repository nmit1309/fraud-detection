"""E3: MỘT delta cho mọi lần chạy, lấy từ dp.delta của config, và delta ghi trong CSV khớp config.

E3 v1 lệch vì config có hai khoá (dp.delta = 1e-6 cho lưới chính, dp.tune_delta = 1e-5 cho tinh
chỉnh) và run_e3 chọn khoá theo phần đang chạy. Nay tune_delta bị cấm và mọi phần dùng config_delta.
"""
import math
from pathlib import Path

import pandas as pd
import pytest

from config import load_config
from records import RUN_COLUMNS, upsert
from run_e3 import CFG_KEYS, check_delta, config_delta, mode_cfg, tuning_row

from fed import run_federated

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"e3_v1": ROOT / "configs" / "e3_v1.yaml", "e3_v2": ROOT / "configs" / "e3.yaml"}


def test_config_delta_single_key():
    assert config_delta({"dp": {"delta": 1e-5}}) == 1e-5
    with pytest.raises(SystemExit):
        config_delta({"dp": {"delta": 1e-6, "tune_delta": 1e-5}})
    with pytest.raises(SystemExit):
        config_delta({"dp": {"delta": None}})
    assert config_delta(load_config(CONFIGS["e3_v2"])) == 1e-6
    assert config_delta(load_config(CONFIGS["e3_v2"], smoke=True)) == 1e-6  # smoke cùng delta


@pytest.mark.parametrize("mode", [4, 0.5])
def test_mode_cfg_uses_config_delta_for_every_dp_mode(run_cfg, mode):
    chosen = {"rounds": 300, "max_grad_norm": 3.0, "lr": 3e-3, "batch_size": 512}
    c = mode_cfg(run_cfg, mode, chosen, 1e-5)
    assert c["delta"] == 1e-5 and c["dp_mode"] == "dp" and all(c[k] == chosen[k] for k in CFG_KEYS)


def test_delta_in_csv_matches_config(run_cfg, tmp_path):
    """Đường chạy thật (mode_cfg -> run_federated -> upsert): cột delta của runs CSV và tuning CSV
    bằng dp.delta của config."""
    delta = config_delta(load_config(CONFIGS["e3_v2"]))
    chosen = {"rounds": 1, "max_grad_norm": 1.0, "lr": 1e-3, "batch_size": 512}
    res = run_federated(mode_cfg(run_cfg | {"client_ids": [0]}, 2, chosen, delta))
    check_delta(res, delta)
    upsert(tmp_path / "runs.csv", [res["row"]], RUN_COLUMNS)
    pd.DataFrame([tuning_row(res | {"sec_per_round": 0.0}, "tune", 0.0017)]).to_csv(
        tmp_path / "tuning.csv", index=False)
    for f in ("runs.csv", "tuning.csv"):
        assert pd.read_csv(tmp_path / f).delta.tolist() == [delta]
    with pytest.raises(SystemExit):
        check_delta(res, delta * 10)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_committed_csv_delta_matches_config(name):
    """Mọi dòng DP trong results/{name}_runs.csv, _sens_runs.csv, _tuning.csv (nếu đã có) mang
    delta của config. Riêng e3_v1_tuning.csv không có cột delta (tinh chỉnh v1 chạy ở 1e-5)."""
    delta = config_delta(load_config(CONFIGS[name]))
    checked = 0
    for suffix in ("runs", "sens_runs", "tuning"):
        path = ROOT / "results" / f"{name}_{suffix}.csv"
        if not path.exists():
            continue
        t = pd.read_csv(path)
        if "delta" not in t:
            assert name == "e3_v1" and suffix == "tuning"
            continue
        dp_rows = t[t.target_epsilon.notna() & ~t.target_epsilon.map(
            lambda e: isinstance(e, float) and math.isinf(e))]
        assert len(dp_rows), path
        assert (dp_rows.delta == delta).all(), (path, sorted(dp_rows.delta.unique()))
        checked += 1
    if not checked:
        pytest.skip(f"chưa có kết quả {name}")


# ---------- chạy tiếp sau khi bị ngắt (run_e3.cleanup, pending) ----------

def test_cleanup_removes_partial_runs(tmp_path):
    """Run A xong (runs.csv + checkpoint + file phụ). Run B bị ngắt sau khi ghi file phụ và
    checkpoint nhưng trước runs.csv. Run C có dòng runs.csv nhưng mất checkpoint. Sau cleanup chỉ
    còn A, ở mọi file; file .tmp bị xoá."""
    from run_e3 import SIDE_FILES, cleanup
    out, ckpt, name = tmp_path / "res", tmp_path / "ckpt", "e3_x"
    out.mkdir(), ckpt.mkdir()
    pd.DataFrame({"run_id": ["A", "C"], "auprc": [0.5, 0.6]}).to_csv(out / f"{name}_runs.csv", index=False)
    for f, _ in SIDE_FILES:
        pd.DataFrame({"run_id": ["A", "A", "B", "C"], "x": [1, 2, 3, 4]}).to_csv(out / f"{name}_{f}.csv", index=False)
    for rid in ("A", "B"):
        (ckpt / f"{rid}.pt").write_bytes(b"x")
    (out / f"{name}_clip.tmp").write_text("partial")
    assert cleanup(out, ckpt, name) == {"A"}
    assert pd.read_csv(out / f"{name}_runs.csv").run_id.tolist() == ["A"]
    for f, _ in SIDE_FILES:
        assert pd.read_csv(out / f"{name}_{f}.csv").run_id.tolist() == ["A", "A"]
    assert sorted(p.name for p in ckpt.iterdir()) == ["A.pt"]
    assert not list(out.glob("*.tmp"))
    assert cleanup(out, ckpt, name) == {"A"}  # chạy lại không đổi gì


def test_save_main_writes_runs_csv_last(tmp_path, monkeypatch):
    import run_e3
    order = []
    monkeypatch.setattr(run_e3, "upsert", lambda path, rows, cols: order.append(path.name))
    run_e3.save_main({"row": {}, "per_bank": [], "history": [], "dp": {"eps_history": [], "clip_history": []}},
                     tmp_path, "e3_x")
    assert order[-1] == "e3_x_runs.csv" and len(order) == 5
