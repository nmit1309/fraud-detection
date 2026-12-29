"""Chi phí nghiệp vụ của một hệ thống cảnh báo (ma trận chi phí của Bahnsen và cộng sự 2013):
bỏ sót gian lận mất số tiền giao dịch, mỗi cảnh báo (đúng hay sai) tốn c, còn lại không tốn gì."""
import numpy as np


def cost_at(y, amount, p, thr, c):
    alert = np.asarray(p) >= thr
    return float(np.sum(np.asarray(amount)[(np.asarray(y) == 1) & ~alert]) + c * alert.sum())


def best_cost_threshold(y, amount, p, c) -> float:
    """Ngưỡng (cảnh báo khi p >= ngưỡng) có chi phí nhỏ nhất; hòa thì ngưỡng cao hơn; inf = không cảnh báo."""
    y, amount, p = np.asarray(y), np.asarray(amount, float), np.asarray(p, float)
    order = np.argsort(-p, kind="stable")
    ends = np.append(np.flatnonzero(np.diff(p[order])), len(p) - 1)  # cuối mỗi nhóm điểm bằng nhau
    lost = (amount * (y == 1)).sum() - np.cumsum((amount * (y == 1))[order])[ends]
    cost = np.r_[(amount * (y == 1)).sum(), lost + c * (ends + 1)]
    i = int(np.flatnonzero(cost <= cost.min() + 1e-9)[0])
    return float("inf") if i == 0 else float(p[order][ends[i - 1]])
