"""Nạp dữ liệu (ULB mặc định, hoặc Sparkov), tách test toàn cục cố định, chia ngân hàng và
tiền xử lý dùng chung. Chọn dataset bằng khoá config `dataset` (OPTIONAL, mặc định ulb)."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import sparkov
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


def dataset_of(cfg: dict) -> tuple[str, str]:
    """(dataset, global_test) của config; thiếu khoá thì lấy mặc định (ulb, random)."""
    return cfg.get("dataset", "ulb"), cfg.get("global_test", "random")


def load_dataset(cfg: dict) -> pd.DataFrame:
    return sparkov.load_sparkov() if dataset_of(cfg)[0] == "sparkov" else load_ulb()


def resolve_test_index(cfg: dict) -> np.ndarray:
    """Test toàn cục của config: ULB như cũ; Sparkov ngẫu nhiên phân tầng hoặc tách theo thẻ."""
    dataset, how = dataset_of(cfg)
    if dataset == "ulb":
        if how != "random":
            raise ValueError("global_test=card chỉ dùng cho dataset=sparkov")
        return global_test_index(load_ulb(), cfg["split_seed"], cfg["global_test_frac"])
    if how == "card":
        return sparkov.card_test_index(cfg["split_seed"], cfg["global_test_frac"])
    return global_test_index(sparkov.load_sparkov(), cfg["split_seed"], cfg["global_test_frac"],
                             path=sparkov.TEST_IDX_PATH)


def check_output_name(cfg: dict, name: str) -> None:
    """Không để kết quả của dataset khác ULB ghi vào file của ULB (vd e1_runs.csv)."""
    dataset = dataset_of(cfg)[0]
    if dataset != "ulb" and dataset not in name:
        raise ValueError(f"dataset={dataset} nhưng tên kết quả {name!r} không chứa {dataset!r}")


def describe_test(cfg: dict) -> str:
    """Tạo/kiểm tra file test toàn cục (gọi trước khi mở tiến trình con) và mô tả nó."""
    df, idx = load_dataset(cfg), resolve_test_index(cfg)
    ds, how = dataset_of(cfg)
    return f"Test toàn cục ({ds}, {how}): {len(idx)} dòng, {int(df.loc[idx, LABEL].sum())} gian lận"


def load_splits(cfg: dict):
    """({bank_id: {train, val, test}}, test toàn cục). bank_id từ 0."""
    df = load_dataset(cfg)
    test_idx = resolve_test_index(cfg)
    rest = df.drop(index=test_idx)
    mpc = {1: cfg["min20_fraud"]} if cfg["variant"] == "min20" else {}
    if cfg.get("min_legit", 0):  # giữ sẵn giao dịch hợp lệ (Sparkov); 0 thì như cũ
        mpc[0] = cfg["min_legit"]
    splits = build_federated_splits(
        rest, LABEL, cfg["n_banks"], cfg["alpha"], seed=cfg["seed"], min_size=cfg["min_size"],
        val_frac=cfg["val_frac"], test_frac=cfg["test_frac"], min_per_class=mpc or None)
    return splits, df.loc[test_idx]


def pool(splits, name: str) -> pd.DataFrame:
    """Gộp một tập (train/val/test) của mọi ngân hàng."""
    return pd.concat([splits[c][name] for c in sorted(splits)])


def features(df: pd.DataFrame, how: str = "fixed") -> tuple[np.ndarray, np.ndarray]:
    """fixed: không dùng thống kê nào của dữ liệu, nên không tốn ngân sách DP.
    standard: đặc trưng của E1 cũ, còn phải chuẩn hoá mean/std sau đó."""
    x = df.drop(columns=LABEL).copy()
    if list(x.columns) == sparkov.FEATURES:  # Sparkov: đặc trưng đã cố định sẵn (sparkov.py)
        pass
    elif how == "fixed":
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
