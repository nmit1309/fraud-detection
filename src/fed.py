"""E1: FedAvg với MLP trong models.py.

Hai engine dùng chung phần train cục bộ và phần đánh giá:
  flower : Flower Simulation (cần Ray)
  loop   : FedAvg tuần tự trong một tiến trình, không cần Flower/Ray

Chạy: python src/fed.py --alpha 100 --variant pure --seeds 42 --engine flower
"""
import argparse
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from data import ROOT, features, load_splits, pool
from metrics import evaluate
from models import MLP, predict_mlp

BATCH = 512


@lru_cache(maxsize=4)
def bank_data(alpha: float, variant: str, seed: int):
    """Đặc trưng chưa chuẩn hoá: ({bank: (x_train, y_train)}, (x_val, y_val), (x_test, y_test))."""
    splits = load_splits(alpha, variant, seed)
    train = {b: features(s["train"]) for b, s in splits.items()}
    # val/test gộp của CẢ 5 ngân hàng, để mọi liên minh được chấm trên cùng một tập
    return train, features(pool(splits, "val")), features(pool(splits, "test"))


def scaler_stats(train, banks):
    """Mean/std toàn cục tính từ (n, tổng, tổng bình phương) của từng ngân hàng tham gia.

    Cho cùng kết quả với fit scaler trên train gộp, nhưng không cần gộp dữ liệu thô.
    """
    xs = [train[b][0].astype(np.float64) for b in banks]
    n = sum(len(x) for x in xs)
    mean = sum(x.sum(0) for x in xs) / n
    var = np.maximum(sum((x ** 2).sum(0) for x in xs) / n - mean ** 2, 0)
    std = np.sqrt(var)
    std[std == 0] = 1.0
    return mean, std


def scale(x, mean, std):
    return ((x - mean) / std).astype(np.float32)


def local_train(state, x, y, epochs, lr, seed):
    """Một ngân hàng train từ trọng số toàn cục; trả về trọng số mới."""
    torch.set_num_threads(1)  # để hai engine cho kết quả giống nhau
    model = MLP(x.shape[1])
    model.load_state_dict(state)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    x, y = torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=gen).split(BATCH):
            opt.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
    return model.state_dict()


def client_seed(seed: int, rnd: int, bank: int) -> int:
    return seed * 100_000 + rnd * 10 + bank


def _run_loop(init_state, train, mean, std, banks, seed, rounds, local_epochs, lr, on_round):
    data = {b: (scale(train[b][0], mean, std), train[b][1]) for b in banks}
    total = sum(len(data[b][1]) for b in banks)
    state = init_state
    on_round(0, state)
    for rnd in range(1, rounds + 1):
        locals_ = {b: local_train(state, *data[b], local_epochs, lr, client_seed(seed, rnd, b))
                   for b in banks}
        state = {k: sum(locals_[b][k] * (len(data[b][1]) / total) for b in banks) for k in state}
        on_round(rnd, state)


def _run_flower(init_state, alpha, variant, mean, std, banks, seed, rounds, local_epochs, lr,
                on_round):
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

        cfg = msg.content["config"]
        bank = int(cfg["banks"][context.node_config["partition-id"]])
        x, y = fed.bank_data(cfg["alpha"], cfg["variant"], cfg["seed"])[0][bank]
        x = fed.scale(x, np.array(cfg["mean"]), np.array(cfg["std"]))
        rnd = int(cfg["server-round"])
        state = fed.local_train(msg.content["arrays"].to_torch_state_dict(), x, y,
                                cfg["epochs"], cfg["lr"], fed.client_seed(cfg["seed"], rnd, bank))
        content = RecordDict({"arrays": ArrayRecord(state),
                              "metrics": MetricRecord({"num-examples": len(y)})})
        return Message(content=content, reply_to=msg)

    class StrictFedAvg(FedAvg):
        """Dừng ngay nếu có ngân hàng lỗi, thay vì lặng lẽ tổng hợp phần còn lại."""

        def aggregate_train(self, server_round, replies):
            replies = list(replies)
            errors = [r.error.reason for r in replies if r.has_error()]
            if errors or len(replies) != len(banks):
                raise RuntimeError(f"Vòng {server_round}: {len(replies)} phản hồi, lỗi: {errors}")
            return super().aggregate_train(server_round, replies)

    server = ServerApp()

    @server.main()
    def main(grid, context):
        def evaluate_fn(rnd, arrays):
            on_round(rnd, arrays.to_torch_state_dict())
            return MetricRecord({"round": rnd})

        n = len(banks)
        strategy = StrictFedAvg(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=n,
                                min_evaluate_nodes=0, min_available_nodes=n)
        cfg = ConfigRecord({"banks": banks, "alpha": float(alpha), "variant": variant,
                            "seed": seed, "epochs": local_epochs, "lr": float(lr),
                            "mean": mean.tolist(), "std": std.tolist()})
        strategy.start(grid=grid, initial_arrays=ArrayRecord(init_state), num_rounds=rounds,
                       train_config=cfg, evaluate_fn=evaluate_fn)

    run_simulation(server_app=server, client_app=client, num_supernodes=len(banks),
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}})


def train_federated(banks=None, alpha=100, variant="pure", seed=42, rounds=100, local_epochs=1,
                    lr=1e-3, engine="flower"):
    """FedAvg trên nhóm ngân hàng `banks` (id 0-4; None = cả 5).

    Trả về val_auprc, test_auprc tại vòng có val_auprc cao nhất (không chọn theo test),
    best_round, test_metrics (cùng chỉ số với baseline) và history theo từng vòng.
    Liên minh rỗng: mô hình ngẫu nhiên, AUPRC = tỉ lệ gian lận của tập chấm.
    """
    train, (xv, yv), (xte, yte) = bank_data(float(alpha), variant, seed)
    banks = sorted(train) if banks is None else sorted(set(banks))
    if not banks:
        return {"val_auprc": float(yv.mean()), "test_auprc": float(yte.mean()),
                "best_round": 0, "test_metrics": {}, "history": []}
    mean, std = scaler_stats(train, banks)
    xv, xte = scale(xv, mean, std), scale(xte, mean, std)

    torch.manual_seed(seed)
    model = MLP(xv.shape[1])
    init_state = {k: v.clone() for k, v in model.state_dict().items()}
    history, best = [], {"score": -1.0}

    def on_round(rnd, state):
        model.load_state_dict(state)
        pv, pt = predict_mlp(model, xv), predict_mlp(model, xte)
        val = float(average_precision_score(yv, pv))
        history.append({"round": rnd, "val_auprc": val,
                        "test_auprc": float(average_precision_score(yte, pt))})
        if rnd > 0 and val > best["score"]:  # vòng 0 là mô hình chưa train
            best.update(score=val, round=rnd, pv=pv, pt=pt)

    if engine == "flower":
        _run_flower(init_state, alpha, variant, mean, std, banks, seed, rounds, local_epochs, lr,
                    on_round)
    elif engine == "loop":
        _run_loop(init_state, train, mean, std, banks, seed, rounds, local_epochs, lr, on_round)
    else:
        raise ValueError(f"engine không hợp lệ: {engine}")
    if len(history) != rounds + 1:
        raise RuntimeError(f"Chỉ chạy được {len(history) - 1}/{rounds} vòng, xem log phía trên.")

    res = evaluate(yv, best["pv"], yte, best["pt"])
    return {"val_auprc": best["score"], "test_auprc": float(res["auprc"]),
            "best_round": best["round"], "test_metrics": res, "history": history}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=100)
    ap.add_argument("--variant", choices=["pure", "min20"], default="pure")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--engine", choices=["flower", "loop"], default="flower")
    a = ap.parse_args()

    rows, hist = [], []
    for seed in a.seeds:
        print("Đang chạy seed", seed, flush=True)
        r = train_federated(None, a.alpha, a.variant, seed, a.rounds, a.local_epochs, a.lr, a.engine)
        cfg = {"rounds": a.rounds, "local_epochs": a.local_epochs, "lr": a.lr}
        rows.append({"setting": "fedavg", "model": "mlp", "alpha": a.alpha, "variant": a.variant,
                     "seed": seed, **r["test_metrics"], "val_auprc": r["val_auprc"],
                     "best_round": r["best_round"], **cfg, "engine": a.engine})
        hist += [{"seed": seed, **h} for h in r["history"]]

    out = pd.DataFrame(rows)
    # tên file có cấu hình để lần chạy tinh chỉnh không ghi đè nhau
    tag = f"alpha{a.alpha:g}_{a.variant}_r{a.rounds}_e{a.local_epochs}_lr{a.lr:g}"
    path = ROOT / "results" / f"e1_fedavg_{tag}.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    pd.DataFrame(hist).to_csv(path.with_name(f"history_fedavg_{tag}.csv"), index=False)
    print(out[["seed", "val_auprc", "auprc", "roc_auc", "f1", "best_round"]].round(4)
          .to_string(index=False))
    if len(a.seeds) > 1:
        print(out[["auprc", "roc_auc", "f1"]].agg(["mean", "std"]).round(4))
    print("Đã lưu:", path)
