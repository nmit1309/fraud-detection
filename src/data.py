"""Nạp ULB, tái tạo đúng phân vùng của notebook 02 và tiền xử lý dùng chung."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from partition import build_federated_splits

ROOT = Path(__file__).resolve().parents[1]
ULB_PATH = ROOT / "creditcard.csv" / "creditcard.csv"
LABEL, N_BANKS = "Class", 5


def load_splits(alpha: float, variant: str = "pure", seed: int = 42):
    """{bank_id: {train, val, test}}. seed=42 cho đúng phân vùng Vóc đã lưu."""
    df = pd.read_csv(ULB_PATH).drop_duplicates(keep="first")
    mpc = {1: 20} if variant == "min20" else None
    return build_federated_splits(df, LABEL, N_BANKS, alpha, seed=seed, min_per_class=mpc)


def pool(splits, name: str) -> pd.DataFrame:
    """Gộp một tập (train/val/test) của mọi ngân hàng."""
    return pd.concat([splits[c][name] for c in sorted(splits)])


def features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """log1p(Amount), Time -> giờ trong ngày; chưa chuẩn hoá."""
    x = df.drop(columns=LABEL).copy()
    x["Amount"] = np.log1p(x["Amount"])
    x["Time"] = (x["Time"] // 3600) % 24
    return x.to_numpy(dtype=np.float32), df[LABEL].to_numpy(dtype=np.int64)


def prepare(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Scaler chỉ fit trên train."""
    (xtr, ytr), (xv, yv), (xte, yte) = map(features, (train, val, test))
    sc = StandardScaler().fit(xtr)
    return (sc.transform(xtr), ytr), (sc.transform(xv), yv), (sc.transform(xte), yte)
