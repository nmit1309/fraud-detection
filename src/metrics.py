"""Chỉ số dùng chung cho mọi thí nghiệm. AUPRC trên test toàn cục là chỉ số chính."""
import warnings

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def best_threshold(y_val, p_val) -> float:
    """Ngưỡng cho F1 cao nhất trên val (không dùng test)."""
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    if len(thr) == 0 or np.sum(y_val) == 0:
        return 0.5
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def evaluate(y_val, p_val, y_test, p_test) -> dict:
    t = best_threshold(y_val, p_val)
    pred = (p_test >= t).astype(int)
    return {
        "auprc": average_precision_score(y_test, p_test),
        "roc_auc": roc_auc_score(y_test, p_test),
        "f1": f1_score(y_test, pred, zero_division=0),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "threshold": t,
    }


def bootstrap_auprc(y, p, n_boot: int, seed: int) -> tuple[float, float]:
    """Khoảng tin cậy 95% (percentile) của AUPRC, lấy mẫu lại phân tầng theo nhãn.

    Phân tầng để mẫu nào cũng có gian lận, kể cả khi test chỉ có vài ca.
    Chỉ sắp xếp điểm số một lần rồi dùng số lần lặp làm trọng số.
    """
    order = np.argsort(-p, kind="stable")
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    ends = np.append(np.flatnonzero(np.diff(p)), len(p) - 1)  # cuối mỗi nhóm điểm bằng nhau
    groups = [np.flatnonzero(y == k) for k in (0, 1)]
    n_pos = len(groups[1])
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        w = np.zeros(len(y))
        for g in groups:
            if len(g):
                w[g] = np.bincount(rng.integers(len(g), size=len(g)), minlength=len(g))
        tp, n = np.cumsum(w * y)[ends], np.cumsum(w)[ends]
        out[i] = np.sum(np.diff(tp, prepend=0) / n_pos * tp / np.maximum(n, 1))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def _weighted_ap(y, p, w) -> float:
    """AUPRC (average precision, xử lý điểm bằng nhau như sklearn) với trọng số mẫu nguyên w."""
    order = np.argsort(-p, kind="stable")
    y, p, w = y[order], p[order], w[order]
    ends = np.append(np.flatnonzero(np.diff(p)), len(p) - 1)
    tp, n = np.cumsum(w * y)[ends], np.cumsum(w)[ends]
    return float(np.sum(np.diff(tp, prepend=0) / tp[-1] * tp / np.maximum(n, 1)))


def bootstrap_auprc_diff(y, p_a, p_b, n_boot: int, seed: int) -> tuple[float, float]:
    """CI 95% (percentile) của AUPRC(p_a) - AUPRC(p_b) trên CÙNG các mẫu lấy lại (bootstrap cặp),
    phân tầng theo nhãn như bootstrap_auprc."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a, float), np.asarray(p_b, float)
    groups = [np.flatnonzero(y == k) for k in (0, 1)]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        w = np.zeros(len(y))
        for g in groups:
            if len(g):
                w[g] = np.bincount(rng.integers(len(g), size=len(g)), minlength=len(g))
        out[i] = _weighted_ap(y, p_a, w) - _weighted_ap(y, p_b, w)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def bank_row(run_id, bank, y_train, y_test, p_test, n_boot, seed) -> dict:
    """Một dòng của file theo ngân hàng. Không có gian lận trong test -> NaN kèm cảnh báo."""
    n_fraud = int(np.sum(y_test))
    auprc = lo = hi = float("nan")
    if n_fraud:
        auprc = float(average_precision_score(y_test, p_test))
        lo, hi = bootstrap_auprc(y_test, p_test, n_boot, seed)
    else:
        warnings.warn(f"{run_id}: ngân hàng {bank} không có gian lận trong test, AUPRC = NaN")
    return {"run_id": run_id, "bank_id": bank, "n_train": len(y_train),
            "n_fraud_train": int(np.sum(y_train)), "n_fraud_test": n_fraud, "auprc": auprc,
            "ci_low": lo, "ci_high": hi, "eps_actual": float("nan")}
