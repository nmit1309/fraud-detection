"""E4: MIA dựa trên loss lên checkpoint vòng cuối của E3 v2 (không train lại).

    python src/run_e4.py --smoke
    python src/run_e4.py --jobs 8

Với mỗi checkpoint (lần chạy), mỗi ngân hàng b:
  thành viên     = mẫu ngẫu nhiên từ train của b;  không thành viên = test riêng của b.
  Cân bằng THEO NHÃN: n_c = min(#train_c, #test_c) mẫu mỗi bên (mia.balanced_sample, seed cố định
  theo (seed lần chạy, b), nên mọi mức eps cùng (alpha, seed) dùng chung một tập đánh giá).
Nhóm: fraud, legit, all (= fraud + legit đã cân bằng). Tấn công: loss (mọi nhóm), calibrated (chỉ
nhóm all; trong một nhãn nó trùng loss). scope = bank (từng ngân hàng, cận DP dùng eps_actual của
ngân hàng đó) và pooled (gộp 5 ngân hàng, cận dùng max_i eps_i; đúng vì mỗi ngân hàng cân bằng).

Ra: results/e4_mia.csv (một dòng mỗi run x scope x bank x group x attack),
    results/e4_mia_roc.csv (ROC pooled trên lưới FPR thang log).
"""
import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

import mia
from config import load_config
from data import ROOT
from fed import bank_data

GROUPS = {"fraud": (1,), "legit": (0,), "all": (0, 1)}
MIA_COLUMNS = [
    "run_id", "mode", "alpha", "variant", "seed", "rounds", "dp_mode", "target_epsilon", "max_grad_norm",
    "delta", "scope", "bank_id", "group", "attack", "eps_bound", "n_member", "n_nonmember", "auc",
    *[mia.tpr_name(t) for t in mia.FPR_TARGETS], "advantage", "eps_lb", "n_raw_exceed",
    "bound_violation", "loss_member_mean", "loss_nonmember_mean",
]
ROC_COLUMNS = ["run_id", "mode", "alpha", "seed", "group", "attack", "eps_bound", "fpr", "tpr"]


def mode_of(c):
    if c["dp_mode"] == "off":
        return f"off{c['rounds']}"
    return "clip_only" if c["dp_mode"] == "clip_only" else f"{float(c['target_epsilon']):g}"


def evaluate_run(path, eps_by_bank, delta, grid):
    torch.set_num_threads(1)
    ck = torch.load(path, weights_only=False)
    c = ck["config"]
    if c["dp_mode"] == "dp" and float(c["delta"]) != delta:
        raise SystemExit(f"{ck['run_id']}: delta {c['delta']} khác {delta}")
    train, _, test, _ = bank_data(c)
    model = None
    parts = []
    for b in sorted(train):
        (xtr, ytr), (xte, yte) = train[b], test[b]
        if model is None:
            model = mia.load_model(ck["state_dict"], xtr.shape[1])
        itr, ite = mia.balanced_sample(ytr, yte, c["seed"], b)
        y = np.concatenate([ytr[itr], yte[ite]]).astype(int)
        margin = np.concatenate([mia.per_sample_margin(model, xtr[itr], ytr[itr]),
                                 mia.per_sample_margin(model, xte[ite], yte[ite])])
        member = np.r_[np.ones(len(itr), int), np.zeros(len(ite), int)]
        parts.append(pd.DataFrame({"bank_id": b, "y": y, "member": member, "margin": margin,
                                   "loss": mia.loss_from_margin(margin),
                                   # hiệu chỉnh theo lớp trong tập đánh giá của từng ngân hàng
                                   "calibrated": mia.calibrated_score(margin, y)}))
    d = pd.concat(parts, ignore_index=True)
    eps_bank = {b: eps_by_bank.get((ck["run_id"], b), math.inf) for b in sorted(train)}
    base = {"run_id": ck["run_id"], "mode": mode_of(c), "alpha": c["alpha"], "variant": c["variant"],
            "seed": c["seed"], "rounds": c["rounds"], "dp_mode": c["dp_mode"],
            "target_epsilon": c.get("target_epsilon") if c["dp_mode"] == "dp" else math.nan,
            "max_grad_norm": c.get("max_grad_norm") if c["dp_mode"] != "off" else math.nan,
            "delta": delta if c["dp_mode"] == "dp" else math.nan}
    rows, roc = [], []
    scopes = [("bank", b, d[d.bank_id == b], eps_bank[b]) for b in sorted(train)]
    scopes.append(("pooled", math.nan, d, max(eps_bank.values())))
    for scope, b, s, eps in scopes:
        for g, labels in GROUPS.items():
            sg = s[s.y.isin(labels)]
            for attack in ("loss", "calibrated") if g == "all" else ("loss",):
                # margin: cùng thứ hạng với −loss (mia.per_sample_margin)
                score = sg.margin.to_numpy() if attack == "loss" else sg.calibrated.to_numpy()
                m = mia.attack_metrics(sg.member.to_numpy(), score, eps, delta)
                rows.append(base | {"scope": scope, "bank_id": b, "group": g, "attack": attack,
                                    "eps_bound": eps, **m,
                                    "loss_member_mean": sg.loss[sg.member == 1].mean(),
                                    "loss_nonmember_mean": sg.loss[sg.member == 0].mean()})
                if scope == "pooled" and len(sg) and sg.member.nunique() == 2:
                    tpr = mia.roc_on_grid(sg.member.to_numpy(), score, grid)
                    roc += [{"run_id": ck["run_id"], "mode": base["mode"], "alpha": c["alpha"],
                             "seed": c["seed"], "group": g, "attack": attack, "eps_bound": eps,
                             "fpr": f, "tpr": t} for f, t in zip(grid, tpr)]
    return rows, roc


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "e4.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config(a.config, a.smoke)
    src, delta = cfg["source"], float(cfg["delta"])
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    grid = np.r_[0.0, np.logspace(math.log10(cfg["roc_grid"]["lo"]), 0, cfg["roc_grid"]["n"])]

    runs = pd.read_csv(ROOT / "results" / f"{src}_runs.csv")
    pb = pd.read_csv(ROOT / "results" / f"{src}_per_bank.csv")
    pb = pb[pb.dp_mode == "dp"]
    eps_by_bank = {(r, int(b)): float(e) for r, b, e in zip(pb.run_id, pb.bank_id, pb.eps_actual)}
    paths = sorted((ROOT / "checkpoints" / src).glob("*.pt"))
    ids = {p.stem for p in paths}
    if ids != set(runs.run_id):
        raise SystemExit(f"checkpoint không khớp {src}_runs.csv: thiếu {sorted(set(runs.run_id) - ids)}, "
                         f"thừa {sorted(ids - set(runs.run_id))}")
    if a.smoke:
        r = runs[(runs.alpha == 1) & (runs.seed == 0)]
        pick = [r[(r.dp == False) & (r.rounds == r.rounds.max()) & r.max_grad_norm.isna()].run_id.iloc[0],  # noqa: E712
                r[(r.dp == False) & r.max_grad_norm.notna()].run_id.iloc[0],  # noqa: E712
                r[r.dp == True].sort_values("target_epsilon").run_id.iloc[0]][:cfg["n_ckpt"]]  # noqa: E712
        paths = [p for p in paths if p.stem in pick]
    print(f"{len(paths)} checkpoint từ checkpoints/{src}", flush=True)

    start, rows, roc = time.time(), [], []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(evaluate_run, p, eps_by_bank, delta, grid) for p in paths]
        for i, f in enumerate(futs, 1):
            r, c = f.result()
            rows += r
            roc += c
            p = next(x for x in r if x["scope"] == "pooled" and x["group"] == "all" and x["attack"] == "calibrated")
            print(f"[{i}/{len(paths)} {time.time() - start:.0f}s] {p['mode']:>9} alpha={p['alpha']:g} "
                  f"seed={p['seed']}: AUC all/calibrated {p['auc']:.4f}", flush=True)
    df = pd.DataFrame(rows)[MIA_COLUMNS].sort_values(
        ["alpha", "mode", "seed", "scope", "bank_id", "group", "attack"], na_position="last")
    df.to_csv(out / f"{cfg['name']}.csv", index=False)
    pd.DataFrame(roc)[ROC_COLUMNS].to_csv(out / f"{cfg['name']}_roc.csv", index=False)
    v = df[df.bound_violation]
    print(f"\nGhi {out / cfg['name']}.csv ({len(df)} dòng). Vi phạm cận DP (Clopper–Pearson 95 %): {len(v)}")
    if len(v):
        print(v[["run_id", "mode", "scope", "bank_id", "group", "attack", "eps_bound", "eps_lb"]].to_string())
    dpr = df[df.dp_mode == "dp"]
    print(f"Điểm ROC thô vượt cận (chưa tính nhiễu lấy mẫu): {int(dpr.n_raw_exceed.sum())} "
          f"ở {int((dpr.n_raw_exceed > 0).sum())}/{len(dpr)} dòng DP")


if __name__ == "__main__":
    main()
