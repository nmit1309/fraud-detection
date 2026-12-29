"""XGBoost liên kết bằng cách tổng hợp cây theo vòng (docs/EXT_PROTOCOL_2.md phần G).

Mỗi vòng, mỗi ngân hàng dựng MỘT cây trên dữ liệu của mình từ margin toàn cục hiện tại; margin toàn cục
cộng trung bình các cây, trọng số theo số mẫu train. Với một ngân hàng thì trùng boosting thường.
Không có DP: cây gửi đi có thể lộ thông tin về dữ liệu train.
"""
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score


def _tree(params, d, base, seed):
    d.set_base_margin(base)
    return xgb.train({**params, "seed": int(seed)}, d, num_boost_round=1)


def train_fed_xgb(train, evals, params, seed):
    """train: {bank: (x, y)}; evals: {tên: x}, phải có "val" kèm params["y_val"].

    Trả về {"best": {tên: margin}, "last": {...}, "best_round", "stop_round", "history": AUPRC val}.
    best: dừng sớm như XGBClassifier (vòng tốt nhất trước khi chờ hết patience); last: vòng cuối."""
    p = dict(params)
    y_val, rounds, patience = p.pop("y_val"), p.pop("n_estimators"), p.pop("early_stopping_rounds")
    p.pop("n_estimators_no_val", None)
    p = {"objective": "binary:logistic", "nthread": p.pop("n_jobs"), "eta": p.pop("learning_rate"), **p}
    n = {b: len(y) for b, (_, y) in train.items()}
    rate = sum(y.sum() for _, y in train.values()) / sum(n.values())
    start = float(np.log(rate / (1 - rate)))
    dtr = {b: xgb.DMatrix(x, label=y) for b, (x, y) in train.items()}
    # mọi dòng cần dự đoán nằm trong MỘT bảng: mỗi cây chỉ dự đoán một lần (1 luồng, kết quả không phụ thuộc số luồng)
    parts = [("train", b) for b in train] + [("eval", k) for k in evals]
    blocks = [train[b][0] for b in train] + [evals[k] for k in evals]
    cut = np.r_[0, np.cumsum([len(x) for x in blocks])]
    where = {q: slice(cut[i], cut[i + 1]) for i, q in enumerate(parts)}
    everything = xgb.DMatrix(np.concatenate(blocks), base_margin=np.zeros(cut[-1]), nthread=1)
    margin = np.full(cut[-1], start)  # cộng dồn ở float64
    total, history, best, stopped = sum(n.values()), [], None, None
    snapshot = lambda: {k: margin[where["eval", k]].copy() for k in evals}
    for r in range(1, rounds + 1):
        trees = {b: _tree(p, dtr[b], margin[where["train", b]], seed * 1_000_003 + r * 101 + b) for b in train}
        for b, t in trees.items():
            t.set_param({"nthread": 1})
            margin += n[b] / total * t.predict(everything, output_margin=True).astype(float)
        mev = {k: margin[where["eval", k]] for k in evals}
        history.append(float(average_precision_score(y_val, mev["val"])))
        if stopped is None:
            if best is None or history[-1] > best[0]:
                best = (history[-1], r, snapshot())
            elif r - best[1] >= patience:
                stopped = r
    return {"best": best[2], "last": snapshot(), "best_round": best[1], "stop_round": stopped or rounds,
            "history": history}
