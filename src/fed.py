"""Lõi FL: run_federated(config) -> dict, dùng MLP trong models.py.

strategy: fedavg | fedprox (FedProx chỉ khác ở loss cục bộ, tổng hợp giống FedAvg).
weighting: samples (mặc định, theo số mẫu train) | uniform (1/K mỗi ngân hàng).
Hai engine dùng chung phần train cục bộ và phần đánh giá:
  loop   : FL tuần tự trong một tiến trình (engine chính)
  flower : Flower Simulation (cần Ray)
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from config import config_hash, hashable, validate_run
from data import features, load_splits, pool
from metrics import bank_row, evaluate
from models import MLP, predict_mlp
from records import base_row, make_run_id, set_seed

# các khoá quyết định dữ liệu của từng ngân hàng (dùng làm khoá cache)
DATA_KEYS = ("alpha", "variant", "seed", "split_seed", "global_test_frac", "n_banks", "val_frac",
             "test_frac", "min_size", "min20_fraud", "preprocessing")
OPTIMIZERS = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}


@lru_cache(maxsize=2)
def _bank_data(key):
    cfg = dict(zip(DATA_KEYS, key))
    how = cfg["preprocessing"]
    splits, global_test = load_splits(cfg)
    train = {b: features(s["train"], how) for b, s in splits.items()}
    test = {b: features(s["test"], how) for b, s in splits.items()}
    # val gộp của CẢ 5 ngân hàng, để mọi liên minh được chấm trên cùng một tập
    return train, features(pool(splits, "val"), how), test, features(global_test, how)


def bank_data(cfg):
    """({bank: train}, val gộp, {bank: test}, test toàn cục), mỗi tập là (x, y)."""
    return _bank_data(tuple(cfg[k] for k in DATA_KEYS))


def scaler_stats(train, banks):
    """Mean/std toàn cục tính từ (n, tổng, tổng bình phương) của từng ngân hàng tham gia.

    Chỉ dùng khi preprocessing=standard (đối chiếu với E1 cũ).
    """
    xs = [train[b][0].astype(np.float64) for b in banks]
    n = sum(len(x) for x in xs)
    mean = sum(x.sum(0) for x in xs) / n
    var = np.maximum(sum((x ** 2).sum(0) for x in xs) / n - mean ** 2, 0)
    std = np.sqrt(var)
    std[std == 0] = 1.0
    return mean, std


def scale(x, stats):
    if stats is None:  # preprocessing=fixed
        return x
    mean, std = stats
    return ((x - mean) / std).astype(np.float32)


def local_train(state, x, y, cfg, seed):
    """Một ngân hàng train từ trọng số toàn cục; trả về trọng số mới.

    strategy=fedprox: loss cộng thêm (mu/2)·||w − w_global||², w_global là bản sao đã detach
    của trọng số nhận đầu vòng. Với mu=0 gradient của số hạng này bằng 0, nên trùng FedAvg.
    """
    torch.set_num_threads(1)  # để hai engine cho kết quả giống nhau
    model = MLP(x.shape[1])
    model.load_state_dict(state)
    model.train()
    prox = cfg["strategy"] == "fedprox"
    anchor = [p.detach().clone() for p in model.parameters()] if prox else None
    opt = OPTIMIZERS[cfg["optimizer"]](model.parameters(), lr=cfg["lr"])
    loss_fn = nn.BCEWithLogitsLoss()
    x, y = torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(cfg["local_epochs"]):
        for idx in torch.randperm(len(x), generator=gen).split(cfg["batch_size"]):
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            if prox:
                loss = loss + cfg["mu"] / 2 * sum(((p - a) ** 2).sum()
                                                  for p, a in zip(model.parameters(), anchor))
            loss.backward()
            opt.step()
    return model.state_dict()


def client_seed(seed: int, rnd: int, bank: int) -> int:
    return seed * 100_000 + rnd * 10 + bank


def client_drift(local_states, global_state) -> float:
    """Trung bình qua các ngân hàng của ||w_i - w|| / ||w||, w = mô hình toàn cục SAU khi tổng
    hợp vòng đó, mọi tham số nối thành một vector. Đo độ tản của các client quanh mô hình chung."""
    flat = lambda s: torch.cat([s[k].detach().flatten().double() for k in global_state])
    g = flat(global_state)
    return float(np.mean([(torch.linalg.norm(flat(s) - g) / torch.linalg.norm(g)).item()
                          for s in local_states]))


def agg_weight(n_samples: int, cfg) -> int:
    """Trọng số (chưa chuẩn hoá) của một ngân hàng khi tổng hợp.
    samples: theo số mẫu train (FedAvg chuẩn); uniform: mọi ngân hàng như nhau, tức 1/K."""
    return n_samples if cfg["weighting"] == "samples" else 1


def _run_loop(init_state, cfg, train, stats, banks, on_round, on_drift):
    data = {b: (scale(train[b][0], stats), train[b][1]) for b in banks}
    weight = {b: agg_weight(len(data[b][1]), cfg) for b in banks}
    total = sum(weight.values())
    state = init_state
    on_round(0, state)
    for rnd in range(1, cfg["rounds"] + 1):
        locals_ = {b: local_train(state, *data[b], cfg, client_seed(cfg["seed"], rnd, b))
                   for b in banks}
        state = {k: sum(locals_[b][k] * (weight[b] / total) for b in banks) for k in state}
        on_drift(rnd, client_drift(locals_.values(), state))
        on_round(rnd, state)


def _run_flower(init_state, cfg, stats, banks, on_round, on_drift):
    # tiến trình con của Ray phải import được các module trong src/
    src = str(Path(__file__).resolve().parent)
    paths = os.environ.get("PYTHONPATH", "")
    if src not in paths.split(os.pathsep):
        os.environ["PYTHONPATH"] = src + (os.pathsep + paths if paths else "")

    from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import ServerApp
    from flwr.serverapp.strategy import FedAvg
    from flwr.simulation import run_simulation

    client = ClientApp()

    @client.train()
    def train_fn(msg, context):
        import fed  # import trong worker để cache dữ liệu được giữ giữa các vòng

        sent = msg.content["config"]
        run_cfg = json.loads(sent["run"])
        bank = int(sent["banks"][context.node_config["partition-id"]])
        stats = (np.array(sent["mean"]), np.array(sent["std"])) if "mean" in sent else None
        x, y = fed.bank_data(run_cfg)[0][bank]
        seed = fed.client_seed(run_cfg["seed"], int(sent["server-round"]), bank)
        state = fed.local_train(msg.content["arrays"].to_torch_state_dict(),
                                fed.scale(x, stats), y, run_cfg, seed)
        content = RecordDict({"arrays": ArrayRecord(state),
                              "metrics": MetricRecord({"num-examples": len(y),
                                                       "agg-weight": fed.agg_weight(len(y), run_cfg)})})
        return Message(content=content, reply_to=msg)

    class StrictFedAvg(FedAvg):
        """Dừng ngay nếu có ngân hàng lỗi, thay vì lặng lẽ tổng hợp phần còn lại."""

        def aggregate_train(self, server_round, replies):
            replies = list(replies)
            errors = [r.error.reason for r in replies if r.has_error()]
            if errors or len(replies) != len(banks):
                raise RuntimeError(f"Vòng {server_round}: {len(replies)} phản hồi, lỗi: {errors}")
            arrays, metrics = super().aggregate_train(server_round, replies)
            on_drift(server_round, client_drift(
                [r.content["arrays"].to_torch_state_dict() for r in replies],
                arrays.to_torch_state_dict()))
            return arrays, metrics

    server = ServerApp()

    @server.main()
    def main(grid, context):
        def evaluate_fn(rnd, arrays):
            on_round(rnd, arrays.to_torch_state_dict())
            return MetricRecord({"round": rnd})

        n = len(banks)
        strategy = StrictFedAvg(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=n,
                                min_evaluate_nodes=0, min_available_nodes=n,
                                weighted_by_key="agg-weight")
        sent = {"banks": banks, "run": json.dumps(cfg)}
        if stats is not None:
            sent.update(mean=stats[0].tolist(), std=stats[1].tolist())
        strategy.start(grid=grid, initial_arrays=ArrayRecord(init_state),
                       num_rounds=cfg["rounds"], train_config=ConfigRecord(sent),
                       evaluate_fn=evaluate_fn)

    run_simulation(server_app=server, client_app=client, num_supernodes=len(banks),
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}})


def run_federated(config: dict) -> dict:
    """Chạy FL trên các ngân hàng config["client_ids"] (id từ 0; None = tất cả).

    Các khoá của config: xem mục `run` trong configs/e1.yaml, cộng alpha, variant, seed.
    Mô hình được báo cáo là mô hình ở VÒNG CUỐI; best_round và val_auprc (AUPRC val cao
    nhất) chỉ để tham khảo. Trả về:
      row       một dòng theo schema CSV (row["auprc"] = AUPRC trên test toàn cục)
      per_bank  một dòng cho mỗi ngân hàng, kể cả ngân hàng không tham gia
      history   AUPRC val và test toàn cục theo từng vòng
      drift     độ lệch client theo vòng (xem client_drift), không ghi vào CSV của E1
      state     state_dict vòng cuối;  config  config đã dùng
    Liên minh rỗng: điểm số hằng, AUPRC = tỉ lệ gian lận của tập chấm.
    """
    cfg = validate_run(dict(config))
    cfg["alpha"] = float(cfg["alpha"])
    ids = range(cfg["n_banks"]) if cfg["client_ids"] is None else cfg["client_ids"]
    banks = cfg["client_ids"] = sorted({int(b) for b in ids})
    if not set(banks) <= set(range(cfg["n_banks"])):
        raise ValueError(f"client_ids phải trong 0..{cfg['n_banks'] - 1}: {banks}")
    # setting tách FedAvg-uniform khỏi FedAvg mà không thêm cột vào schema CSV
    setting = cfg["strategy"] + ("_uniform" if cfg["weighting"] == "uniform" else "")
    run_id = make_run_id(setting, "mlp", cfg, config_hash(hashable(cfg)))

    train, (xv, yv), bank_test, (xte, yte) = bank_data(cfg)
    stats = scaler_stats(train, banks) if cfg["preprocessing"] == "standard" and banks else None
    xv, xte = scale(xv, stats), scale(xte, stats)

    set_seed(cfg["seed"])
    model = MLP(xv.shape[1])
    init_state = {k: v.clone() for k, v in model.state_dict().items()}
    history, drift, last = [], [], {"state": init_state, "pv": np.zeros(len(yv)), "pt": np.zeros(len(yte))}

    def on_round(rnd, state):
        model.load_state_dict(state)
        pv, pt = predict_mlp(model, xv), predict_mlp(model, xte)
        history.append({"run_id": run_id, "seed": cfg["seed"], "round": rnd,
                        "val_auprc": float(average_precision_score(yv, pv)),
                        "test_auprc": float(average_precision_score(yte, pt))})
        last.update(state={k: v.clone() for k, v in state.items()}, pv=pv, pt=pt)

    def on_drift(rnd, value):
        drift.append({"run_id": run_id, "seed": cfg["seed"], "round": rnd, "drift": value})

    if banks:
        if cfg["engine"] == "flower":
            _run_flower(init_state, cfg, stats, banks, on_round, on_drift)
        else:
            _run_loop(init_state, cfg, train, stats, banks, on_round, on_drift)
        if len(history) != cfg["rounds"] + 1:
            raise RuntimeError(f"Chỉ chạy được {len(history) - 1}/{cfg['rounds']} vòng.")
        best = max(history[1:], key=lambda h: h["val_auprc"])  # vòng 0 chưa train
        model.load_state_dict(last["state"])
    else:
        best = {"val_auprc": float(yv.mean()), "round": 0}

    res = evaluate(yv, last["pv"], yte, last["pt"])
    per_bank = []
    for b in sorted(train):
        xb, yb = bank_test[b]
        pb = predict_mlp(model, scale(xb, stats)) if banks else np.zeros(len(yb))
        per_bank.append(bank_row(run_id, b, train[b][1], yb, pb, cfg["n_bootstrap"], cfg["seed"]))

    row = base_row(setting, "mlp", cfg, run_id) | res | {
        "val_auprc": best["val_auprc"], "best_round": best["round"],
        "final_round_auprc": res["auprc"], "client_ids": " ".join(map(str, banks)),
        "n_fraud_train": int(sum(train[b][1].sum() for b in banks)),
        **{k: cfg[k] for k in ("rounds", "local_epochs", "lr", "engine", "strategy", "mu",
                               "target_epsilon", "noise_multiplier", "max_grad_norm", "delta",
                               "optimizer", "batch_size")}}
    return {"row": row, "per_bank": per_bank, "history": history, "drift": drift,
            "state": last["state"], "config": cfg}
