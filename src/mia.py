"""E4: tấn công suy luận thành viên (MIA) dựa trên loss, và kiểm tra cận DP.

Mô hình đe doạ: kẻ tấn công có mô hình toàn cục VÒNG CUỐI và một bản ghi (x, y), đoán bản ghi có
nằm trong tập train của một ngân hàng hay không. Không shadow model, không LiRA: đây là tấn công
yếu, kết quả là CẬN DƯỚI của rủi ro thật.

Tấn công (điểm cao = đoán là thành viên):
  loss        điểm = −loss (Yeom et al. 2018), loss = BCE của mô hình trên (x, y). Tính qua margin
              (per_sample_margin), cùng thứ hạng với −loss nhưng không bị tràn dưới.
  calibrated  hiệu chỉnh theo lớp: loss được chuẩn hoá trong từng nhãn bằng hạng (ECDF) trong tập
              đánh giá của nhãn đó, điểm = −hạng. Không dùng nhãn thành viên. Trong MỘT nhãn, phép
              biến đổi đơn điệu nên AUC/ROC trùng với `loss`; khác biệt chỉ có khi gộp hai nhãn.

Cận DP: với (eps, delta)-DP mức mẫu, mọi tấn công thoả TPR <= e^eps·FPR + delta và
TNR <= e^eps·FNR + delta. ROC thực nghiệm có nhiễu lấy mẫu (vd. ở FPR = 0 thì mọi TP >= 1 đều
"vượt" cận), nên một điểm chỉ được coi là VI PHẠM khi cận dưới Clopper–Pearson của TPR (TNR) và cận
trên của FPR (FNR) vẫn vượt cận; eps_lb là cận dưới thực nghiệm của eps tương ứng.
"""
import math

import numpy as np
import torch
from scipy.stats import beta, rankdata
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

from models import MLP

FPR_TARGETS = (0.01, 0.001)
CP_ALPHA = 0.05  # mức của mỗi phía Clopper–Pearson
SAMPLE_SEED_OFFSET = 4_000  # seed lấy mẫu thành viên tách khỏi seed train


def load_model(state_dict, n_in):
    """Mô hình ở float64: ở float32 phần lớn loss của mẫu hợp lệ tràn dưới thành đúng 0 (ties),
    làm tấn công yếu đi giả tạo; kẻ tấn công có trọng số thì tính được ở độ chính xác bất kỳ."""
    model = MLP(n_in)
    model.load_state_dict(state_dict)
    model.double().eval()
    return model


def per_sample_margin(model, x, y):
    """m = (2y − 1)·logit. BCE = softplus(−m), CÙNG một hàm giảm của m cho cả hai nhãn, nên xếp hạng
    theo −loss trùng hệt xếp hạng theo m; nhưng m không bị tràn dưới (loss của mẫu hợp lệ có logit
    rất âm vẫn bằng đúng 0 cả ở float64, tạo ties giả). Điểm tấn công dùng m, loss chỉ để báo cáo."""
    with torch.no_grad():
        logits = model(torch.as_tensor(x, dtype=torch.float64)).numpy()
    return (2 * np.asarray(y, float) - 1) * logits


def loss_from_margin(m):
    return np.logaddexp(0.0, -m)  # softplus(−m) = BCE


def per_sample_loss(model, x, y):
    return loss_from_margin(per_sample_margin(model, x, y))


def balanced_sample(y_train, y_test, seed, bank):
    """Chỉ số (train, test) cân bằng THEO TỪNG NHÃN: với nhãn c lấy n_c = min(#train_c, #test_c)
    mẫu ngẫu nhiên (không lặp) từ mỗi bên. Trả về (idx_train, idx_test)."""
    rng = np.random.default_rng([SAMPLE_SEED_OFFSET, seed, bank])
    tr, te = [], []
    for c in (0, 1):
        a, b = np.flatnonzero(y_train == c), np.flatnonzero(y_test == c)
        n = min(len(a), len(b))
        tr.append(np.sort(rng.choice(a, n, replace=False)))
        te.append(np.sort(rng.choice(b, n, replace=False)))
    return np.concatenate(tr), np.concatenate(te)


def calibrated_score(margin, y):
    """−(hạng chuẩn hoá của loss trong nhãn của nó) = hạng chuẩn hoá của margin, trong (0, 1].
    Loss giảm theo margin nên hạng của −loss = hạng của margin (tính trên margin để khỏi ties giả)."""
    margin = np.asarray(margin, float)
    s = np.empty_like(margin)
    for c in np.unique(y):
        m = y == c
        s[m] = rankdata(margin[m]) / m.sum()
    return s


def cp_bounds(k, n, a=CP_ALPHA):
    """Clopper–Pearson một phía mức a: (cận dưới, cận trên) của tỉ lệ k/n."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    lo = np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.0)
    hi = np.where(k < n, beta.ppf(1 - a, k + 1, n - k), 1.0)
    return lo, hi


def _eps_side(tp, n_pos, fp, n_neg, delta):
    """max log((TPR_lo − delta) / FPR_hi) qua mọi ngưỡng; -inf nếu không ngưỡng nào có TPR_lo > delta."""
    tpr_lo, _ = cp_bounds(tp, n_pos)
    _, fpr_hi = cp_bounds(fp, n_neg)
    ok = tpr_lo > delta
    if not ok.any():
        return -math.inf
    return float(np.max(np.log((tpr_lo[ok] - delta) / fpr_hi[ok])))


def attack_metrics(member, score, eps=None, delta=None):
    """member: 1 = thành viên, 0 = không; score: điểm tấn công. eps None/inf = không có cận DP."""
    member = np.asarray(member).astype(int)
    n_pos, n_neg = int(member.sum()), int((1 - member).sum())
    out = {"n_member": n_pos, "n_nonmember": n_neg}
    if n_pos == 0 or n_neg == 0:
        return out | {"auc": math.nan, "advantage": math.nan, "eps_lb": math.nan,
                      "n_raw_exceed": 0, "bound_violation": False,
                      **{tpr_name(t): math.nan for t in FPR_TARGETS}}
    fpr, tpr, _ = roc_curve(member, score, drop_intermediate=False)
    out["auc"] = roc_auc_score(member, score)
    out["advantage"] = float(np.max(tpr - fpr))
    for t in FPR_TARGETS:  # cần ít nhất một FP được phép: n_neg * t >= 1
        out[tpr_name(t)] = float(tpr[fpr <= t + 1e-12].max()) if n_neg * t >= 1 else math.nan
    if eps is None or not math.isfinite(eps):
        return out | {"eps_lb": math.nan, "n_raw_exceed": 0, "bound_violation": False}
    tp, fp = np.rint(tpr * n_pos), np.rint(fpr * n_neg)
    tn, fn = n_neg - fp, n_pos - tp
    # điểm thô vượt cận (không tính nhiễu lấy mẫu), ở cả hai phía
    raw = (tpr > math.exp(eps) * fpr + delta + 1e-12) | \
          (tn / n_neg > math.exp(eps) * fn / n_pos + delta + 1e-12)
    eps_lb = max(_eps_side(tp, n_pos, fp, n_neg, delta), _eps_side(tn, n_neg, fn, n_pos, delta))
    return out | {"eps_lb": eps_lb, "n_raw_exceed": int(raw.sum()), "bound_violation": eps_lb > eps}


def tpr_name(t):
    return f"tpr_at_fpr_{t:g}"


def roc_on_grid(member, score, grid):
    """TPR lớn nhất với FPR <= g, cho mỗi g trong grid (để vẽ ROC thang log mà không lưu cả đường)."""
    fpr, tpr, _ = roc_curve(np.asarray(member).astype(int), score, drop_intermediate=False)
    return np.array([tpr[fpr <= g + 1e-12].max() for g in grid])
