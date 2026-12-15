"""E1: baseline tập trung (gộp train của 5 ngân hàng). Chạy qua run_e1.py."""
from config import config_hash, hashable, merge, validate_run
from data import LABEL, load_splits, pool, prepare
from metrics import bank_row, evaluate
from models import train_model
from records import base_row, make_run_id, set_seed


def run_central(cfg: dict, baselines: dict) -> list[dict]:
    validate_run(cfg)
    splits, global_test = load_splits(cfg)
    banks = sorted(splits)
    (xtr, ytr), (xv, yv), (xte, yte), *bank_test = prepare(
        pool(splits, "train"), pool(splits, "val"), global_test,
        *(splits[b]["test"] for b in banks), how=cfg["preprocessing"])
    out = []
    for name in baselines["models"]:
        params = merge(baselines[name], baselines["central_overrides"].get(name, {}))
        run_id = make_run_id("central", name, cfg, config_hash([hashable(cfg), params]))
        set_seed(cfg["seed"])
        predict, model = train_model(name, xtr, ytr, xv, yv, cfg["seed"], params)
        row = base_row("central", name, cfg, run_id) | evaluate(yv, predict(xv), yte, predict(xte))
        row["n_fraud_train"] = int(ytr.sum())
        per_bank = [bank_row(run_id, b, splits[b]["train"][LABEL], yb, predict(xb),
                             cfg["n_bootstrap"], cfg["seed"])
                    for b, (xb, yb) in zip(banks, bank_test)]
        out.append({"row": row, "per_bank": per_bank, "history": [], "model": model,
                    "config": cfg})
    return out
