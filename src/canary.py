"""Canary cho đối chứng dương của E4 (docs/EXT_PROTOCOL.md phần C).

Ở mỗi ngân hàng, chọn ngẫu nhiên n_in + n_out giao dịch HỢP LỆ trong train và lật nhãn thành gian lận.
n_in mẫu ở lại train (thành viên), n_out mẫu bị loại khỏi train (không thành viên). Hai nửa hoán đổi được
cho nhau, nên khác biệt điểm tấn công chỉ có thể đến từ việc có được train hay không.
"""
import numpy as np

SEED_OFFSET = 6_000


def plant(train: dict, n_in: int, n_out: int, seed: int):
    """({bank: (x, y)} đã cài canary, {bank: (x_in, x_out)}). Không sửa `train` (dữ liệu trong cache)."""
    out, canaries = {}, {}
    for b, (x, y) in train.items():
        legit = np.flatnonzero(y == 0)
        if len(legit) < n_in + n_out:
            raise ValueError(f"ngân hàng {b}: chỉ có {len(legit)} mẫu hợp lệ")
        pick = np.random.default_rng([SEED_OFFSET, seed, b]).permutation(legit)[:n_in + n_out]
        inside, outside = pick[:n_in], pick[n_in:]
        canaries[b] = (x[inside].copy(), x[outside].copy())
        y2 = y.copy()
        y2[inside] = 1
        keep = np.ones(len(y), bool)
        keep[outside] = False
        out[b] = (x[keep], y2[keep])
    return out, canaries
