"""Lõi FL: run_federated(config) -> dict, dùng MLP trong models.py.

strategy: fedavg | fedprox (FedProx chỉ khác ở loss cục bộ, tổng hợp giống FedAvg).
weighting: samples (mặc định, theo số mẫu train) | uniform (1/K mỗi ngân hàng).
dp_mode: off | clip_only | dp. DP-SGD MỨC MẪU bằng Opacus, mỗi ngân hàng một accountant RDP
  cộng dồn qua mọi vòng; epsilon toàn hệ = max_i epsilon_i (parallel composition). Xem dp.py.
Hai engine dùng chung phần train cục bộ và phần đánh giá:
  loop   : FL tuần tự trong một tiến trình (engine chính)
  flower : Flower Simulation (cần Ray)
"""
import json
import math
import os
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from opacus import GradSampleModule
from opacus.accountants import RDPAccountant
from opacus.optimizers import DPOptimizer
from sklearn.metrics import average_precision_score
from torch import nn

import dp
from config import OPTIONAL, config_hash, hashable, validate_run
from data import features, load_splits, pool
from metrics import bank_row, evaluate
from models import MLP, predict_mlp
from records import base_row, make_run_id, set_seed

# các khoá quyết định dữ liệu của từng ngân hàng (dùng làm khoá cache)
DATA_KEYS = ("alpha", "variant", "seed", "split_seed", "global_test_frac", "n_banks", "val_frac",
             "test_frac", "min_size", "min20_fraud", "preprocessing", "dataset", "global_test",
             "min_legit")
OPTIMIZERS = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}
NOISE_SEED_OFFSET = 7_919  # generator nhiễu DP tách khỏi generator lấy mẫu
CLIP_KEYS = ("n_fraud", "n_fraud_clipped", "n_legit", "n_legit_clipped")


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
    # checkpoint cũ (trước dataset 2) không có các khoá OPTIONAL: lấy mặc định
    return _bank_data(tuple(cfg.get(k, OPTIONAL.get(k)) for k in DATA_KEYS))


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


def local_train_dp(state, x, y, cfg, seed, plan):
    """Như local_train nhưng là DP-SGD mức mẫu (Opacus); trả về (trọng số mới, số bước DP,
    thống kê cắt). Thống kê cắt: {"n_fraud", "n_fraud_clipped", "n_legit", "n_legit_clipped"},
    đếm qua mọi bước, một mẫu bị cắt khi chuẩn gradient của nó (nối mọi tham số) > C.

    Mỗi bước: batch lấy bằng Poisson sampling tỉ lệ q (mỗi mẫu vào batch độc lập với xác suất
    q), gradient từng mẫu của BCE (cùng loss với local_train, không pos_weight) được cắt về chuẩn
    <= C, cộng lại, thêm nhiễu N(0, (sigma*C)^2), chia cho batch kỳ vọng q*n, rồi bước optimizer
    như cũ (Adam -> DP-Adam). sigma = 0 là clip_only. Số bước mỗi epoch = round(1/q), khớp với
    số bước mà dp.plan đã dùng để tính sigma; người gọi ghi số bước trả về vào accountant.
    """
    torch.set_num_threads(1)
    net = MLP(x.shape[1])
    net.load_state_dict(state)
    net.train()
    model = GradSampleModule(net, loss_reduction="mean")
    opt = DPOptimizer(OPTIMIZERS[cfg["optimizer"]](model.parameters(), lr=cfg["lr"]),
                      noise_multiplier=plan["sigma"], max_grad_norm=plan["C"],
                      expected_batch_size=plan["batch"], loss_reduction="mean",
                      generator=torch.Generator().manual_seed(seed + NOISE_SEED_OFFSET))
    loss_fn = nn.BCEWithLogitsLoss()
    x, y = torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    steps, clip = 0, dict.fromkeys(CLIP_KEYS, 0)
    for _ in range(cfg["local_epochs"]):
        for _ in range(plan["steps_per_epoch"]):
            idx = (torch.rand(len(x), generator=gen) < plan["q"]).nonzero().squeeze(1)
            if len(idx) == 0:  # xác suất (1-q)^n, không đáng kể với n >= 700
                raise RuntimeError("Poisson sampling ra batch rỗng")
            opt.zero_grad()
            with warnings.catch_warnings():
                # Opacus: đầu vào không cần gradient nên hook backward cảnh báo; vô hại
                warnings.filterwarnings("ignore", message="Full backward hook is firing")
                loss_fn(model(x[idx]), y[idx]).backward()
            with torch.no_grad():  # cùng chuẩn mà Opacus dùng để cắt
                norms = torch.stack([g.reshape(len(idx), -1).norm(2, dim=1)
                                     for g in opt.grad_samples], 1).norm(2, dim=1)
                over, fraud = norms > plan["C"], y[idx] > 0.5
                clip["n_fraud"] += int(fraud.sum())
                clip["n_fraud_clipped"] += int((over & fraud).sum())
                clip["n_legit"] += int((~fraud).sum())
                clip["n_legit_clipped"] += int((over & ~fraud).sum())
            opt.step()
            steps += 1
    return net.state_dict(), steps, clip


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


def _run_loop(init_state, cfg, train, stats, banks, on_round, on_drift, dp_plan, on_dp, update_hook=None):
    data = {b: (scale(train[b][0], stats), train[b][1]) for b in banks}
    weight = {b: agg_weight(len(data[b][1]), cfg) for b in banks}
    total = sum(weight.values())
    state = init_state
    on_round(0, state)
    for rnd in range(1, cfg["rounds"] + 1):
        locals_ = {}
        for b in banks:
            seed = client_seed(cfg["seed"], rnd, b)
            if dp_plan:
                locals_[b], steps, clip = local_train_dp(state, *data[b], cfg, seed, dp_plan[b])
                on_dp(rnd, b, steps, clip)
            else:
                locals_[b] = local_train(state, *data[b], cfg, seed)
        if update_hook is not None:
            update_hook(rnd, state, locals_)
        state = {k: sum(locals_[b][k] * (weight[b] / total) for b in banks) for k in state}
        on_drift(rnd, client_drift(locals_.values(), state))
        on_round(rnd, state)


def _run_flower(init_state, cfg, stats, banks, on_round, on_drift, dp_plan, on_dp):
    """Flower tạo lại client mỗi vòng (trong worker Ray), nên accountant KHÔNG nằm ở client:
    client báo số bước DP đã chạy, StrictFedAvg (cấp simulation, tiến trình chính) gọi on_dp
    để ghi vào accountant duy nhất của ngân hàng đó trong run_federated."""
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
        args = (msg.content["arrays"].to_torch_state_dict(), fed.scale(x, stats), y, run_cfg, seed)
        metrics = {"num-examples": len(y), "agg-weight": fed.agg_weight(len(y), run_cfg),
                   "bank": bank}
        if "dp-plan" in sent:
            state, metrics["dp-steps"], clip = fed.local_train_dp(
                *args, json.loads(sent["dp-plan"])[str(bank)])
            metrics.update({f"clip-{k}": v for k, v in clip.items()})
        else:
            state = fed.local_train(*args)
        content = RecordDict({"arrays": ArrayRecord(state), "metrics": MetricRecord(metrics)})
        return Message(content=content, reply_to=msg)

    class StrictFedAvg(FedAvg):
        """Dừng ngay nếu có ngân hàng lỗi, thay vì lặng lẽ tổng hợp phần còn lại."""

        def aggregate_train(self, server_round, replies):
            replies = list(replies)
            errors = [r.error.reason for r in replies if r.has_error()]
            if errors or len(replies) != len(banks):
                raise RuntimeError(f"Vòng {server_round}: {len(replies)} phản hồi, lỗi: {errors}")
            if dp_plan:
                for r in replies:
                    m = r.content["metrics"]
                    on_dp(server_round, int(m["bank"]), int(m["dp-steps"]),
                          {k: int(m[f"clip-{k}"]) for k in CLIP_KEYS})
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
        if dp_plan:
            sent["dp-plan"] = json.dumps({str(b): p for b, p in dp_plan.items()})
        strategy.start(grid=grid, initial_arrays=ArrayRecord(init_state),
                       num_rounds=cfg["rounds"], train_config=ConfigRecord(sent),
                       evaluate_fn=evaluate_fn)

    run_simulation(server_app=server, client_app=client, num_supernodes=len(banks),
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}})


def prepare(config: dict):
    """(config đã kiểm tra và chuẩn hoá, setting, run_id); không chạy gì."""
    cfg = validate_run(dict(config))
    cfg["alpha"] = float(cfg["alpha"])
    ids = range(cfg["n_banks"]) if cfg["client_ids"] is None else cfg["client_ids"]
    banks = cfg["client_ids"] = sorted({int(b) for b in ids})
    if not set(banks) <= set(range(cfg["n_banks"])):
        raise ValueError(f"client_ids phải trong 0..{cfg['n_banks'] - 1}: {banks}")
    # setting tách FedAvg-uniform khỏi FedAvg mà không thêm cột vào schema CSV
    setting = cfg["strategy"] + ("_uniform" if cfg["weighting"] == "uniform" else "")
    return cfg, setting, make_run_id(setting, "mlp", cfg, config_hash(hashable(cfg)))


def run_federated(config: dict, train_hook=None, update_hook=None) -> dict:
    """Chạy FL trên các ngân hàng config["client_ids"] (id từ 0; None = tất cả).

    Các khoá của config: xem mục `run` trong configs/e1.yaml, cộng alpha, variant, seed.
    Mô hình được báo cáo là mô hình ở VÒNG CUỐI; best_round và val_auprc (AUPRC val cao
    nhất) chỉ để tham khảo. Trả về:
      row       một dòng theo schema CSV (row["auprc"] = AUPRC trên test toàn cục)
      per_bank  một dòng cho mỗi ngân hàng, kể cả ngân hàng không tham gia
      history   AUPRC val và test toàn cục theo từng vòng
      drift     độ lệch client theo vòng (xem client_drift), không ghi vào CSV của E1
      dp        {"plan": {bank: q, T, sigma, ...}, "eps_history": epsilon theo vòng và ngân hàng,
                 "accountant_history": {bank: [(sigma, q, số bước)]}, "clip_history": số mẫu
                 gian lận / hợp lệ và số bị cắt, theo vòng và ngân hàng}; rỗng khi dp_mode=off
      state     state_dict vòng cuối;  config  config đã dùng
    train_hook: hàm {bank: (x, y)} -> {bank: (x, y)} sửa tập train trước khi chạy (vd. cài canary,
    canary.py). Chỉ cho engine loop. KHÔNG nằm trong run_id, nên kết quả phải ghi vào file riêng.
    update_hook: hàm (vòng, trọng số toàn cục ĐẦU vòng, {bank: trọng số cục bộ}), chỉ để quan sát những gì máy
    chủ thấy (fl_attack.py); không được sửa trọng số. Chỉ cho engine loop, không nằm trong run_id.
    Liên minh rỗng: điểm số hằng, AUPRC = tỉ lệ gian lận của tập chấm.

    DP (dp_mode=dp): DP MỨC MẪU, (epsilon_i, delta) cho dữ liệu train của từng ngân hàng i, mỗi
    ngân hàng MỘT accountant RDP cộng dồn qua mọi vòng (cả hai engine). sigma_i tính trước khi
    train từ target_epsilon_i với T_i = rounds * local_epochs * round(1/q_i), q_i = batch/n_i.
    Epsilon toàn hệ = max_i epsilon_i (parallel composition, dữ liệu các ngân hàng rời nhau),
    ghi vào row["eps_actual_max"]; per_bank có eps_actual, noise_multiplier từng ngân hàng.
    clip_only: cắt gradient, sigma = 0, eps_actual = inf. off: không DP, eps NaN.
    """
    cfg, setting, run_id = prepare(config)
    banks = cfg["client_ids"]

    train, (xv, yv), bank_test, (xte, yte) = bank_data(cfg)
    if (train_hook or update_hook) is not None and cfg["engine"] != "loop":
        raise ValueError("train_hook, update_hook chỉ dùng với engine=loop")
    if train_hook is not None:
        train = train_hook(train)
    stats = scaler_stats(train, banks) if cfg["preprocessing"] == "standard" and banks else None
    xv, xte = scale(xv, stats), scale(xte, stats)

    set_seed(cfg["seed"])
    model = MLP(xv.shape[1])
    init_state = {k: v.clone() for k, v in model.state_dict().items()}
    history, drift, last = [], [], {"state": init_state, "pv": np.zeros(len(yv)), "pt": np.zeros(len(yte))}

    mode = cfg["dp_mode"]
    dp_plan = dp.plan(cfg, {b: len(train[b][1]) for b in banks}) if mode != "off" else {}
    accountants = {b: RDPAccountant() for b in dp_plan} if mode == "dp" else {}
    eps_history, clip_history, steps_done = [], [], {b: 0 for b in dp_plan}

    def on_dp(rnd, bank, steps, clip):
        expected = cfg["local_epochs"] * dp_plan[bank]["steps_per_epoch"]
        if steps != expected:
            raise RuntimeError(f"Vòng {rnd}, ngân hàng {bank}: {steps} bước DP, cần {expected}")
        steps_done[bank] += steps
        clip_history.append({"run_id": run_id, "round": rnd, "bank_id": bank, **clip})
        if mode == "dp":  # MỘT accountant mỗi ngân hàng, không bao giờ reset
            dp.account(accountants[bank], dp_plan[bank]["sigma"], dp_plan[bank]["q"], steps)

    def on_round(rnd, state):
        model.load_state_dict(state)
        pv, pt = predict_mlp(model, xv), predict_mlp(model, xte)
        history.append({"run_id": run_id, "seed": cfg["seed"], "round": rnd,
                        "val_auprc": float(average_precision_score(yv, pv)),
                        "test_auprc": float(average_precision_score(yte, pt))})
        if rnd and accountants:
            eps_history.extend({"run_id": run_id, "seed": cfg["seed"], "round": rnd, "bank_id": b,
                                "eps": dp.epsilon(acc, cfg["delta"])} for b, acc in accountants.items())
        last.update(state={k: v.clone() for k, v in state.items()}, pv=pv, pt=pt)

    def on_drift(rnd, value):
        drift.append({"run_id": run_id, "seed": cfg["seed"], "round": rnd, "drift": value})

    if banks:
        if cfg["engine"] == "flower":
            _run_flower(init_state, cfg, stats, banks, on_round, on_drift, dp_plan, on_dp)
        else:
            _run_loop(init_state, cfg, train, stats, banks, on_round, on_drift, dp_plan, on_dp, update_hook)
        if len(history) != cfg["rounds"] + 1:
            raise RuntimeError(f"Chỉ chạy được {len(history) - 1}/{cfg['rounds']} vòng.")
        short = {b: n for b, n in steps_done.items() if n != dp_plan[b]["steps"]}
        if short:
            raise RuntimeError(f"Số bước DP khác kế hoạch: {short}")
        best = max(history[1:], key=lambda h: h["val_auprc"])  # vòng 0 chưa train
        model.load_state_dict(last["state"])
    else:
        best = {"val_auprc": float(yv.mean()), "round": 0}

    res = evaluate(yv, last["pv"], yte, last["pt"])
    eps = {b: (dp.epsilon(accountants[b], cfg["delta"]) if mode == "dp" else math.inf)
           for b in dp_plan}
    per_bank = []
    for b in sorted(train):
        xb, yb = bank_test[b]
        pb = predict_mlp(model, scale(xb, stats)) if banks else np.zeros(len(yb))
        p = dp_plan.get(b, {})  # ngân hàng không tham gia / dp_mode=off: NaN
        per_bank.append(bank_row(run_id, b, train[b][1], yb, pb, cfg["n_bootstrap"], cfg["seed"]) | {
            "eps_actual": eps.get(b, math.nan), "dp_mode": mode,
            "target_epsilon": p.get("target_epsilon", math.nan),
            "noise_multiplier": p.get("sigma", math.nan), "sample_rate": p.get("q", math.nan),
            "dp_steps": p.get("steps", math.nan)})

    row = base_row(setting, "mlp", cfg, run_id) | res | {
        "val_auprc": best["val_auprc"], "best_round": best["round"],
        "final_round_auprc": res["auprc"], "client_ids": " ".join(map(str, banks)),
        "n_fraud_train": int(sum(train[b][1].sum() for b in banks)),
        "eps_actual_max": max(eps.values()) if eps else math.nan,
        **{k: cfg[k] for k in ("rounds", "local_epochs", "lr", "engine", "strategy", "mu",
                               "max_grad_norm", "delta", "optimizer", "batch_size")},
        # list theo ngân hàng ghi thành "8 8 4 4 4" để vừa một ô CSV
        **{k: " ".join(f"{v:g}" for v in cfg[k]) if isinstance(cfg[k], list) else cfg[k]
           for k in ("target_epsilon", "noise_multiplier")}}
    dp_info = {"plan": dp_plan, "eps_history": eps_history, "clip_history": clip_history,
               "accountant_history": {b: list(acc.history) for b, acc in accountants.items()}}
    return {"row": row, "per_bank": per_bank, "history": history, "drift": drift, "dp": dp_info,
            "state": last["state"], "config": cfg}
