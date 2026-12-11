"""Chia dữ liệu theo Dirichlet cho mô phỏng Federated Learning (nhiều ngân hàng).

Sơ đồ chia (label-based Dirichlet, Hsu et al. 2019):
    với mỗi lớp k, lấy p_k ~ Dir(alpha * 1_N) rồi chia các mẫu thuộc lớp k
    cho N client theo tỉ lệ p_k.
    alpha lớn (vd 100)  -> gần IID: mọi ngân hàng có tỉ lệ gian lận gần như nhau.
    alpha nhỏ (vd 0.1)  -> non-IID mạnh: gian lận dồn vào một vài ngân hàng.

Sau khi chia, mỗi ngân hàng tự tách train/val/test (phân tầng khi có thể).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def dirichlet_partition(
    labels: np.ndarray,
    n_clients: int,
    alpha: float,
    seed: int = 42,
    min_size: int = 1000,
    max_retries: int = 1000,
    min_per_class: dict | None = None,
) -> list[np.ndarray]:
    """Trả về danh sách mảng chỉ số (index theo vị trí) cho từng client.

    Lấy mẫu lại toàn bộ cho tới khi mọi client có ít nhất `min_size` mẫu,
    tránh ngân hàng gần như rỗng khi alpha nhỏ.

    `min_per_class` (vd {1: 20}): trước khi chia Dirichlet, mỗi client được giữ
    sẵn m mẫu của lớp k; phần còn lại của lớp k mới chia theo Dir(alpha).
    Nhờ vậy ngân hàng nào cũng có gian lận mà vẫn giữ độ lệch do alpha quyết định.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    min_per_class = min_per_class or {}
    for k, m in min_per_class.items():
        if m * n_clients > int((labels == k).sum()):
            raise ValueError(f"Lớp {k} không đủ mẫu để giữ {m} mẫu cho mỗi client.")

    for _ in range(max_retries):
        client_idx: list[list[int]] = [[] for _ in range(n_clients)]
        for k in classes:
            idx_k = np.flatnonzero(labels == k)
            rng.shuffle(idx_k)
            m = int(min_per_class.get(k, 0))
            if m:
                reserved, idx_k = idx_k[: m * n_clients], idx_k[m * n_clients :]
                for c in range(n_clients):
                    client_idx[c].extend(reserved[c * m : (c + 1) * m].tolist())
            p = rng.dirichlet(np.full(n_clients, alpha))
            cuts = (np.cumsum(p) * len(idx_k)).astype(int)[:-1]
            for c, part in enumerate(np.split(idx_k, cuts)):
                client_idx[c].extend(part.tolist())
        sizes = [len(ix) for ix in client_idx]
        if min(sizes) >= min_size:
            return [np.sort(np.array(ix, dtype=np.int64)) for ix in client_idx]

    raise RuntimeError(
        f"Không tìm được phân vùng với min_size={min_size} sau {max_retries} lần "
        f"(alpha={alpha}). Hãy giảm min_size."
    )


def split_train_val_test(
    df: pd.DataFrame,
    label_col: str,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Tách một ngân hàng thành train/val/test.

    Phân tầng theo nhãn nếu mỗi lớp có >= 3 mẫu; nếu không (ngân hàng gần như
    không có gian lận khi alpha nhỏ) thì chia ngẫu nhiên.
    """
    y = df[label_col]
    strat = y if y.value_counts().min() >= 3 and y.nunique() > 1 else None
    rest, test = train_test_split(df, test_size=test_frac, stratify=strat, random_state=seed)
    y_rest = rest[label_col]
    strat = y_rest if y_rest.value_counts().min() >= 2 and y_rest.nunique() > 1 else None
    train, val = train_test_split(
        rest, test_size=val_frac / (1 - test_frac), stratify=strat, random_state=seed
    )
    return {"train": train, "val": val, "test": test}


def build_federated_splits(
    df: pd.DataFrame,
    label_col: str,
    n_clients: int,
    alpha: float,
    seed: int = 42,
    min_size: int = 1000,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    min_per_class: dict | None = None,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Dirichlet -> từng ngân hàng -> train/val/test. Key ngoài là id ngân hàng."""
    parts = dirichlet_partition(
        df[label_col].to_numpy(), n_clients, alpha, seed, min_size, min_per_class=min_per_class
    )
    return {
        c: split_train_val_test(df.iloc[ix], label_col, val_frac, test_frac, seed + c)
        for c, ix in enumerate(parts)
    }


def partition_stats(
    splits: dict[int, dict[str, pd.DataFrame]], label_col: str
) -> pd.DataFrame:
    """Bảng thống kê nhãn: mỗi dòng = (ngân hàng, tập)."""
    rows = []
    for c, sets in splits.items():
        for name, d in sets.items():
            n_fraud = int(d[label_col].sum())
            rows.append(
                {
                    "bank": c,
                    "split": name,
                    "n": len(d),
                    "n_normal": len(d) - n_fraud,
                    "n_fraud": n_fraud,
                    "fraud_rate_%": 100 * n_fraud / max(len(d), 1),
                }
            )
    return pd.DataFrame(rows)


def save_splits(splits: dict[int, dict[str, pd.DataFrame]], out_dir: str | Path) -> None:
    """Lưu thành out_dir/bank_{i}/{train,val,test}.parquet (giữ cột index gốc)."""
    out_dir = Path(out_dir)
    for c, sets in splits.items():
        d = out_dir / f"bank_{c}"
        d.mkdir(parents=True, exist_ok=True)
        for name, part in sets.items():
            part.to_parquet(d / f"{name}.parquet", index=True)
