"""LiRA với shadow model (Carlini và cộng sự 2022, bản global variance), docs/EXT_PROTOCOL_2.md phần D.

masks: các mô hình đi theo cặp bù nhau, nên mỗi mẫu nằm trong đúng một nửa số mô hình.
scores: lấy từng mô hình làm mục tiêu, các mô hình còn lại làm shadow.
"""
import numpy as np

SEED_OFFSET = 7_000


def masks(n, n_models, seed, bank):
    """(n_models, n) bool: mẫu nào ở trong train của mô hình nào."""
    if n_models % 2:
        raise ValueError("n_models phải chẵn")
    half = np.random.default_rng([SEED_OFFSET, seed, bank]).random((n_models // 2, n)) < 0.5
    out = np.empty((n_models, n), bool)
    out[0::2], out[1::2] = half, ~half
    return out


def scores(margin, member):
    """margin, member: (n_models, n) của MỘT nhãn. Trả về (n_models, n) log N(in) − log N(out)."""
    m, w = np.asarray(margin, float), np.asarray(member, bool)
    out = np.empty_like(m)
    for t in range(len(m)):
        rest = np.arange(len(m)) != t
        x, i = m[rest], w[rest]
        o = ~i
        mu_in, mu_out = (x * i).sum(0) / i.sum(0), (x * o).sum(0) / o.sum(0)
        s_in = np.sqrt((((x - mu_in) ** 2) * i).sum() / (i.sum() - i.shape[1]))
        s_out = np.sqrt((((x - mu_out) ** 2) * o).sum() / (o.sum() - o.shape[1]))
        out[t] = (-np.log(s_in) - (m[t] - mu_in) ** 2 / (2 * s_in ** 2)
                  + np.log(s_out) + (m[t] - mu_out) ** 2 / (2 * s_out ** 2))
    return out
