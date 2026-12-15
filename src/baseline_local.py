"""E1: local-only. Mỗi ngân hàng tự train, chấm trên test toàn cục và test của chính nó.

Chạy qua run_e1.py.
"""
from config import config_hash, hashable, validate_run
from data import load_splits, prepare
from metrics import bank_row, evaluate
from models import train_model
from records import base_row, make_run_id, set_seed


def run_local(cfg: dict, baselines: dict) -> list[dict]:
    validate_run(cfg)
    splits, global_test = load_splits(cfg)
    out = []
    for bank, s in splits.items():
        # tiền xử lý và ngưỡng đều chỉ dùng dữ liệu của chính ngân hàng đó
        (xtr, ytr), (xv, yv), (xte, yte), (xb, yb) = prepare(
            s["train"], s["val"], global_test, s["test"], how=cfg["preprocessing"])
        for name in baselines["models"]:
            run_id = make_run_id("local", name, cfg, config_hash([hashable(cfg), baselines[name]]), bank)
            set_seed(cfg["seed"])
            predict, model = train_model(name, xtr, ytr, xv, yv, cfg["seed"], baselines[name])
            row = base_row("local", name, cfg, run_id) | evaluate(yv, predict(xv), yte, predict(xte))
            row.update(bank=bank, n_fraud_train=int(ytr.sum()))
            per_bank = [bank_row(run_id, bank, ytr, yb, predict(xb), cfg["n_bootstrap"],
                                 cfg["seed"])]
            out.append({"row": row, "per_bank": per_bank, "history": [], "model": model,
                        "config": cfg})
    return out
