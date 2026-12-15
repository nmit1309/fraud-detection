"""Đọc và kiểm tra config. Mọi siêu tham số nằm trong configs/*.yaml."""
import hashlib
import json
from pathlib import Path

import yaml

RUN_KEYS = {
    "alpha", "variant", "seed", "client_ids", "split_seed", "global_test_frac", "n_banks",
    "val_frac", "test_frac", "min_size", "min20_fraud", "preprocessing", "engine", "strategy",
    "mu", "rounds", "local_epochs", "optimizer", "lr", "batch_size", "dp", "target_epsilon",
    "noise_multiplier", "max_grad_norm", "delta", "n_bootstrap", "weighting",
}
# Khoá thêm sau E1: được phép thiếu (lấy mặc định), và bị bỏ khỏi hash khi bằng mặc định,
# để run_id của các lần chạy cũ không đổi.
OPTIONAL = {"weighting": "samples"}
CHOICES = {"variant": {"pure", "min20"}, "preprocessing": {"fixed", "standard"},
           "engine": {"loop", "flower"}, "optimizer": {"adam", "sgd"},
           "strategy": {"fedavg", "fedprox"}, "weighting": {"samples", "uniform"}}


def merge(base: dict, over: dict) -> dict:
    """Gộp đệ quy, giá trị trong `over` được ưu tiên."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path, smoke: bool = False) -> dict:
    """`inherit: e1.yaml` (đường dẫn tương đối với file này) = lấy file đó làm nền rồi ghi đè."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent, over = cfg.pop("inherit", None), cfg.pop("smoke", {})
    if parent:
        cfg = merge(load_config(path.parent / parent, smoke), cfg)
    return merge(cfg, over) if smoke else cfg


def validate_run(cfg: dict) -> dict:
    """Báo lỗi nếu thiếu/thừa khoá hoặc yêu cầu tính năng chưa có, thay vì lặng lẽ bỏ qua.

    Trả về bản sao có thêm giá trị mặc định của các khoá OPTIONAL; không sửa `cfg`."""
    cfg = OPTIONAL | cfg
    missing, extra = RUN_KEYS - set(cfg), set(cfg) - RUN_KEYS
    if missing or extra:
        raise ValueError(f"Config sai: thiếu {sorted(missing)}, thừa {sorted(extra)}")
    for k, allowed in CHOICES.items():
        if cfg[k] not in allowed:
            raise ValueError(f"{k}={cfg[k]!r} không hợp lệ, chọn trong {sorted(allowed)}")
    if cfg["rounds"] < 1:
        raise ValueError("rounds phải >= 1")
    if cfg["dp"]:
        raise NotImplementedError("dp=true chưa được cài đặt")
    if cfg["mu"] < 0:
        raise ValueError("mu phải >= 0")
    if cfg["strategy"] == "fedavg" and cfg["mu"]:
        raise ValueError("mu chỉ dùng với strategy=fedprox; fedavg cần mu=0")
    return cfg


def hashable(cfg: dict) -> dict:
    """Config dùng để băm run_id: bỏ các khoá OPTIONAL đang ở giá trị mặc định."""
    return {k: v for k, v in cfg.items() if not (k in OPTIONAL and v == OPTIONAL[k])}


def config_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]
