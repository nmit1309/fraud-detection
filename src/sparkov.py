"""Dataset thứ hai: Sparkov (Kaggle kartik2112/fraud-detection), để kiểm tra tính khái quát.

Quy trình (cố định, không dùng thống kê nào của dữ liệu):
  1. gộp fraudTrain.csv + fraudTest.csv (theo thứ tự đó), bỏ trùng theo trans_num;
     index = số thứ tự dòng (từ 0) trong bảng gộp;
  2. lấy mẫu con phân tầng theo nhãn xuống SUBSAMPLE_N dòng (seed 2026),
     lưu index vào data/sparkov/subsample_idx.npy;
  3. đặc trưng bằng biến đổi cố định theo từng dòng (FEATURES);
  4. test toàn cục: data.global_test_index(..., path=TEST_IDX_PATH) như ULB, hoặc
     tách theo thẻ (card_test_index) chỉ để kiểm tra rò rỉ.
Các file .npy đã lưu là mốc chung: tính lại ra khác thì dừng, không ghi đè.
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "sparkov"
RAW_FILES = ("fraudTrain.csv", "fraudTest.csv")
OUT_DIR = ROOT / "data" / "sparkov"
SUBSAMPLE_PATH = OUT_DIR / "subsample_idx.npy"
TEST_IDX_PATH = OUT_DIR / "global_test_idx.npy"
CARD_TEST_IDX_PATH = OUT_DIR / "global_test_idx_card.npy"
# bản đặc trưng đã tính của mẫu con (cache, không commit); đổi FEATURE_VERSION khi đổi đặc trưng
FEATURE_VERSION = 1
CACHE_PATH = OUT_DIR / f"features_v{FEATURE_VERSION}.parquet"

SUBSAMPLE_N = 300_000
SUBSAMPLE_SEED = 2026
LABEL = "Class"  # cùng tên cột nhãn với ULB để data.py dùng chung
GROUP = "cc_num"  # chỉ dùng để tách test theo thẻ, KHÔNG phải đặc trưng

# viết cứng: không suy ra từ dữ liệu
CATEGORIES = ("entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
              "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
              "shopping_net", "shopping_pos", "travel")
FEATURES = ["amt_log", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "age", "dist", "city_pop_log",
            "gender_m"] + [f"cat_{c}" for c in CATEGORIES]
EARTH_RADIUS_KM = 6371.0


@lru_cache(maxsize=1)
def load_raw() -> pd.DataFrame:
    """Bảng gộp đã bỏ trùng theo trans_num; index = số thứ tự dòng trong bảng gộp."""
    parts = [pd.read_csv(RAW_DIR / f, index_col=0) for f in RAW_FILES]
    df = pd.concat(parts, ignore_index=True)
    return df.drop_duplicates("trans_num", keep="first").rename(columns={"is_fraud": LABEL})


def _check_or_save(path: Path, idx: np.ndarray) -> np.ndarray:
    idx = np.sort(np.asarray(idx)).astype(np.int64)
    if path.exists():
        if not np.array_equal(np.load(path), idx):
            raise RuntimeError(f"Tính lại khác với {path}. Kiểm tra dữ liệu gốc, seed hoặc "
                               "phiên bản scikit-learn.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp, idx)
        os.replace(tmp, path)
    return idx


def subsample_index(raw: pd.DataFrame) -> np.ndarray:
    """SUBSAMPLE_N dòng, phân tầng theo nhãn (giữ tỉ lệ gian lận gốc), seed SUBSAMPLE_SEED."""
    keep, _ = train_test_split(raw.index.to_numpy(), train_size=SUBSAMPLE_N,
                               stratify=raw[LABEL], random_state=SUBSAMPLE_SEED)
    return _check_or_save(SUBSAMPLE_PATH, keep)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=np.float64))
                              for v in (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def featurize(raw: pd.DataFrame) -> pd.DataFrame:
    """Biến đổi cố định theo từng dòng (không mean/std); trả về FEATURES + nhãn, giữ index.

    Bỏ: first, last, street, city, state, zip, job, cc_num, trans_num, merchant, unix_time,
    dob gốc, lat/long gốc, merch_lat/merch_long gốc."""
    unknown = set(raw["category"]) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"category ngoài danh sách cố định: {sorted(unknown)}")
    if not set(raw["gender"]) <= {"F", "M"}:
        raise ValueError(f"gender lạ: {sorted(set(raw['gender']))}")
    t = pd.to_datetime(raw["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S")
    hour = t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600
    dow = t.dt.dayofweek  # thứ Hai = 0
    birth_year = pd.to_datetime(raw["dob"], format="%Y-%m-%d").dt.year
    out = pd.DataFrame(index=raw.index)
    out["amt_log"] = np.log1p(raw["amt"]) / 10
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["dow_sin"], out["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    out["age"] = (t.dt.year - birth_year) / 100
    out["dist"] = haversine_km(raw["lat"], raw["long"], raw["merch_lat"], raw["merch_long"]) / 500
    out["city_pop_log"] = np.log1p(raw["city_pop"]) / 15
    out["gender_m"] = (raw["gender"] == "M").astype(np.float64)
    for c in CATEGORIES:
        out[f"cat_{c}"] = (raw["category"] == c).astype(np.float64)
    out = out.astype(np.float32)
    out[LABEL] = raw[LABEL].astype(np.int64)
    assert list(out.columns) == FEATURES + [LABEL]
    return out


def _build() -> pd.DataFrame:
    raw = load_raw()
    idx = subsample_index(raw)
    sub = raw.loc[idx]
    out = featurize(sub)
    out[GROUP] = sub[GROUP].astype(np.int64)
    return out


@lru_cache(maxsize=1)
def _load_with_groups() -> pd.DataFrame:
    """Mẫu con đã có đặc trưng, kèm cc_num. Đọc cache nếu có, và kiểm tra cache khớp index."""
    if CACHE_PATH.exists():
        df = pd.read_parquet(CACHE_PATH)
        if (not SUBSAMPLE_PATH.exists()
                or not np.array_equal(df.index.to_numpy(), np.load(SUBSAMPLE_PATH))
                or list(df.columns) != FEATURES + [LABEL, GROUP]):
            raise RuntimeError(f"{CACHE_PATH} không khớp subsample_idx.npy hoặc FEATURES; xoá file "
                               "cache rồi chạy lại.")
        return df
    df = _build()
    tmp = CACHE_PATH.with_name(f"{CACHE_PATH.stem}.{os.getpid()}.tmp.parquet")
    df.to_parquet(tmp, index=True)
    os.replace(tmp, CACHE_PATH)
    return df


def load_sparkov() -> pd.DataFrame:
    """FEATURES + nhãn (không có cc_num), index = dòng trong bảng gộp."""
    return _load_with_groups().drop(columns=GROUP)


def card_groups() -> pd.Series:
    """cc_num theo index của load_sparkov(); chỉ dùng cho test tách theo thẻ."""
    return _load_with_groups()[GROUP]


def card_test_index(split_seed: int, frac: float) -> np.ndarray:
    """Test tách THEO THẺ: GroupShuffleSplit theo cc_num, `frac` số thẻ. Chỉ để đo rò rỉ."""
    groups = card_groups()
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=split_seed)
    _, test_pos = next(gss.split(groups.index.to_numpy(), groups=groups.to_numpy()))
    return _check_or_save(CARD_TEST_IDX_PATH, groups.index.to_numpy()[test_pos])
