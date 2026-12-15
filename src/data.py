"""Nạp ULB, tách test toàn cục cố định, chia ngân hàng và tiền xử lý dùng chung."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from partition import build_federated_splits

ROOT = Path(__file__).resolve().parents[1]
ULB_PATH = ROOT / "creditcard.csv" / "creditcard.csv"
TEST_IDX_PATH = ROOT / "data" / "global_test_idx.npy"
LABEL = "Class"


@lru_cache(maxsize=1)
def load_ulb() -> pd.DataFrame:
    """Index = số thứ tự dòng (từ 0) trong creditcard.csv gốc, đã bỏ dòng trùng."""
    return pd.read_csv(ULB_PATH).drop_duplicates(keep="first")


def global_test_index(df: pd.DataFrame, split_seed: int, frac: float,
                      path: Path = TEST_IDX_PATH) -> np.ndarray:
    """Nhãn index (không phải vị trí) của test toàn cục, phân tầng theo nhãn.

    File đã lưu là mốc chung của mọi thí nghiệm: nếu tính lại ra khác thì dừng,
    không ghi đè.
    """
    _, test = train_test_split(df.index.to_numpy(), test_size=frac, stratify=df[LABEL],
                               random_state=split_seed)
    idx = np.sort(test).astype(np.int64)
    if path.exists():
        if not np.array_equal(np.load(path), idx):
            raise RuntimeError(f"Test toàn cục tính lại khác với {path}. Kiểm tra split_seed, "
                               "global_test_frac, dữ liệu gốc hoặc phiên bản scikit-learn.")
    else:
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp, idx)
        os.replace(tmp, path)
    return idx


def load_splits(cfg: dict):
    """({bank_id: {train, val, test}}, test toàn cục). bank_id từ 0."""
    df = load_ulb()
    test_idx = global_test_index(df, cfg["split_seed"], cfg["global_test_frac"])
    rest = df.drop(index=test_idx)
    mpc = {1: cfg["min20_fraud"]} if cfg["variant"] == "min20" else None
    splits = build_federated_splits(
        rest, LABEL, cfg["n_banks"], cfg["alpha"], seed=cfg["seed"], min_size=cfg["min_size"],
        val_frac=cfg["val_frac"], test_frac=cfg["test_frac"], min_per_class=mpc)
    return splits, df.loc[test_idx]


def pool(splits, name: str) -> pd.DataFrame:
    """Gộp một tập (train/val/test) của mọi ngân hàng."""
    return pd.concat([splits[c][name] for c in sorted(splits)])


def features(df: pd.DataFrame, how: str = "fixed") -> tuple[np.ndarray, np.ndarray]:
    """fixed: không dùng thống kê nào của dữ liệu, nên không tốn ngân sách DP.
    standard: đặc trưng của E1 cũ, còn phải chuẩn hoá mean/std sau đó."""
    x = df.drop(columns=LABEL).copy()
    if how == "fixed":
        x["Amount"] = np.log1p(x["Amount"]) / 10
        x["Time"] = (x["Time"] % 86400) / 86400
    else:
        x["Amount"] = np.log1p(x["Amount"])
        x["Time"] = (x["Time"] // 3600) % 24
    return x.to_numpy(dtype=np.float32), df[LABEL].to_numpy(dtype=np.int64)


def prepare(train: pd.DataFrame, *others: pd.DataFrame, how: str = "fixed"):
    """[(x, y), ...] cho train rồi tới từng tập còn lại. standard: scaler chỉ fit trên train."""
    sets = [features(d, how) for d in (train, *others)]
    if how == "standard":
        sc = StandardScaler().fit(sets[0][0])
        sets = [(sc.transform(x), y) for x, y in sets]
    return sets
