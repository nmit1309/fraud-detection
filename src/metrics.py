"""Chỉ số dùng chung cho mọi thí nghiệm. AUPRC là chỉ số chính."""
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