"""Schema CSV chung và ghi kết quả. Ghi lại cùng run_id thì thay dòng cũ, không nhân đôi."""
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# 17 cột đầu là schema CSV FedAvg của E1 cũ, giữ nguyên thứ tự
RUN_COLUMNS = [
    "setting", "model", "alpha", "variant", "seed", "auprc", "roc_auc", "f1", "precision",
    "recall", "threshold", "val_auprc", "best_round", "rounds", "local_epochs", "lr", "engine",
    "split_seed", "strategy", "mu", "dp", "target_epsilon", "eps_actual_max", "noise_multiplier",
    "max_grad_norm", "delta", "final_round_auprc",
    "run_id", "bank", "n_fraud_train", "client_ids", "optimizer", "batch_size", "preprocessing",
]
# 9 cột đầu như E1/E2; các cột DP thêm cuối (NaN khi dp_mode=off hoặc ngân hàng không tham gia)
BANK_COLUMNS = ["run_id", "bank_id", "n_train", "n_fraud_train", "n_fraud_test", "auprc",
                "ci_low", "ci_high", "eps_actual",
                "dp_mode", "target_epsilon", "noise_multiplier", "sample_rate", "dp_steps"]
# DP: epsilon theo vòng của từng ngân hàng (run_federated(...)["dp"]["eps_history"])
DP_EPS_COLUMNS = ["run_id", "seed", "round", "bank_id", "eps"]
# DP: số mẫu gian lận / hợp lệ và số bị cắt gradient, theo vòng và ngân hàng
CLIP_COLUMNS = ["run_id", "round", "bank_id", "n_fraud", "n_fraud_clipped", "n_legit",
                "n_legit_clipped"]
HISTORY_COLUMNS = ["run_id", "seed", "round", "val_auprc", "test_auprc"]
# E2: độ lệch client theo vòng (fed.client_drift), file riêng để không đổi schema history
DRIFT_COLUMNS = ["run_id", "setting", "alpha", "variant", "seed", "mu", "round", "drift"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_run_id(setting, model, cfg, digest, bank=None) -> str:
    b = "" if bank is None else f"_b{bank}"
    return f"{setting}_{model}_a{cfg['alpha']:g}_{cfg['variant']}_s{cfg['seed']}{b}_{digest}"


def base_row(setting, model, cfg, run_id) -> dict:
    return {"setting": setting, "model": model, "alpha": cfg["alpha"], "variant": cfg["variant"],
            "seed": cfg["seed"], "split_seed": cfg["split_seed"], "dp": cfg["dp"],
            "preprocessing": cfg["preprocessing"], "run_id": run_id}


def upsert(path: Path, rows: list[dict], columns: list[str]) -> None:
    if not rows:
        return
    new = pd.DataFrame(rows)
    unknown = set(new) - set(columns)
    if unknown:
        raise ValueError(f"Cột ngoài schema: {sorted(unknown)}")
    new = new.reindex(columns=columns)
    if path.exists():
        old = pd.read_csv(path, float_precision="round_trip")
        old = old[~old["run_id"].isin(new["run_id"])]
        if len(old):
            new = pd.concat([old.astype(object), new.astype(object)], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    new.to_csv(tmp, index=False)
    replace_retry(tmp, path)


REPLACE_TRIES, REPLACE_WAIT = 10, 0.5


def replace_retry(src: Path, dst: Path, tries: int = REPLACE_TRIES, wait: float = REPLACE_WAIT) -> None:
    """os.replace, thử lại khi Windows báo PermissionError (file đích đang bị tiến trình khác mở, vd.
    trình quét virus hay trình theo dõi file của VS Code). Tối đa `tries` lần, cách nhau `wait` giây;
    mỗi lần phải thử lại thì ghi cảnh báo. Hết lượt thì ném lại lỗi."""
    for i in range(1, tries + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            if i == tries:
                raise
            warnings.warn(f"os.replace {Path(dst).name} lỗi ({e}); thử lại lần {i + 1}/{tries} sau {wait}s",
                          RuntimeWarning, stacklevel=2)
            print(f"CẢNH BÁO: os.replace {Path(dst).name} lỗi, thử lại lần {i + 1}/{tries}", flush=True)
            time.sleep(wait)
