"""Thí nghiệm bổ sung để giảm hạn chế (docs/EXT_PROTOCOL.md, configs/ext.yaml).

    python src/run_ext.py --smoke --jobs 2
    python src/run_ext.py --jobs 6 --parts mu_tune

  mu_tune       FedProx, chọn mu trên val gộp vòng cuối, hạt giống 97–99 -> ext_mu_tune.csv
  fedprox       FedProx với mu đã chọn, hạt giống 5–9 (thêm 0–4 nếu mu khác mu cũ) -> ext_fedprox_runs.csv
  canary_pilot  chọn số epoch cục bộ cho canary, hạt giống 97 -> ext_canary_pilot.csv
  canary        lưới chính canary -> ext_canary.csv
Ghi vào results/ext_*.csv, không động tới file của E1–E6. Lần chạy đã có trong CSV thì bỏ qua.
"""
import argparse
import math
import sys
from itertools import product

import numpy as np
import pandas as pd
import torch

import mia
from canary import plant
from config import load_config
from data import ROOT, describe_test
from fed import prepare, run_federated
from fl_attack import Observer
from records import BANK_COLUMNS, RUN_COLUMNS, upsert

PARTS = ("mu_tune", "fedprox", "canary_pilot", "canary")
MU_COLUMNS = ["mu", "alpha", "variant", "seed", "final_val_auprc", "final_test_auprc", "run_id"]
CANARY_COLUMNS = ["run_id", "mode", "alpha", "variant", "seed", "rounds", "local_epochs", "scope", "bank_id",
                  "eps_bound", "n_member", "n_nonmember", "auc", *[mia.tpr_name(t) for t in mia.FPR_TARGETS],
                  "advantage", "eps_lb", "n_raw_exceed", "bound_violation", "loss_member_mean",
                  "loss_nonmember_mean", "auprc_global"]


# phần H: ba mức kẻ tấn công trên cùng canary
ATTACK_COLUMNS = ["run_id", "attack", *CANARY_COLUMNS[1:]]


def job_fl(run_cfg):
    r = run_federated(run_cfg)
    return r["row"], r["per_bank"], r["history"][-1]["val_auprc"]


def canary_cfg(run, p, mode, seed, epochs):
    cfg = {**run, "alpha": float(p["alpha"]), "variant": p["variant"], "seed": seed,
           "rounds": p["rounds"], "local_epochs": epochs}
    if mode == "clip_only":
        cfg |= {"dp": False, "dp_mode": "clip_only", "max_grad_norm": float(p["max_grad_norm"])}
    elif mode != "off":
        cfg |= {"dp": True, "dp_mode": "dp", "target_epsilon": float(mode),
                "max_grad_norm": float(p["max_grad_norm"]), "delta": float(p["delta"])}
    return cfg


def canary_id(cfg, p):
    """run_id của run_federated không biết về canary, nên thêm tiền tố và số canary."""
    return f"canary{p['n_in']}-{p['n_out']}_{prepare(cfg)[2]}"


def job_canary(cfg, p, mode):
    """Train một mô hình có canary rồi chấm tấn công loss của E4 trên canary (nhãn đã lật = 1)."""
    held, seen = {}, {}

    def hook(train):
        new, held["c"] = plant(train, p["n_in"], p["n_out"], cfg["seed"])
        seen["o"] = Observer({b: (np.concatenate(c), np.ones(sum(map(len, c)))) for b, c in held["c"].items()})
        return new

    res = run_federated(cfg, train_hook=hook, update_hook=lambda *a: seen["o"](*a))
    obs = seen["o"].scores(res["state"])
    eps = {r["bank_id"]: (r["eps_actual"] if res["config"]["dp"] else math.inf) for r in res["per_bank"]}
    model, parts = None, []
    for b, (xi, xo) in held["c"].items():
        if model is None:
            model = mia.load_model(res["state"], xi.shape[1])
        x = np.concatenate([xi, xo])
        m = mia.per_sample_margin(model, x, np.ones(len(x)))
        parts.append(pd.DataFrame({"bank_id": b, "member": np.r_[np.ones(len(xi), int), np.zeros(len(xo), int)],
                                   "margin": m, "loss": mia.loss_from_margin(m),
                                   **{k: obs[k][b] for k in obs}}))
    d = pd.concat(parts, ignore_index=True)
    base = {"run_id": canary_id(cfg, p), "mode": str(mode), "alpha": cfg["alpha"], "variant": cfg["variant"],
            "seed": cfg["seed"], "rounds": cfg["rounds"], "local_epochs": cfg["local_epochs"],
            "auprc_global": res["row"]["auprc"]}
    scopes = [("bank", b, d[d.bank_id == b], eps[b]) for b in sorted(eps)] + \
             [("pooled", math.nan, d, max(eps.values()))]
    rows = [base | {"scope": s, "bank_id": b, "eps_bound": e,
                    "loss_member_mean": g.loss[g.member == 1].mean(),
                    "loss_nonmember_mean": g.loss[g.member == 0].mean(),
                    **mia.attack_metrics(g.member, g.margin, e, float(p["delta"]))} for s, b, g, e in scopes]
    more = [base | {"attack": k, "scope": s, "bank_id": b, "eps_bound": e,
                    **mia.attack_metrics(g.member, g[c], e, float(p["delta"]))}
            for k, c in (("final", "margin"), ("participant", "participant"), ("server", "server"))
            for s, b, g, e in scopes]
    return rows, more


def call(fn, args):
    torch.set_num_threads(1)
    return fn(*args)


def call_isolated(fn, args):
    """Mỗi việc một tiến trình mới: bộ nhớ không tích dần qua các việc, một tiến trình chết không kéo theo việc khác."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(1) as ex:
        return ex.submit(call, fn, args).result()


def run_jobs(jobs, n_proc, on_done):
    """jobs: [(nhãn, hàm, tham số)]; ghi kết quả ngay khi xong từng việc."""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    start, failed = time.time(), []
    with ThreadPoolExecutor(n_proc) as ex:
        fut = {ex.submit(call_isolated, fn, args): label for label, fn, args in jobs}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                on_done(f.result())
            except Exception as e:
                failed.append(fut[f])
                print(f"LỖI {fut[f]}: {e!r}", flush=True)
                continue
            print(f"[{i}/{len(jobs)} {time.time() - start:.0f}s] {fut[f]}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} lần chạy lỗi: {failed}")


def done_ids(path):
    return set(pd.read_csv(path).run_id) if path.exists() else set()


def pick_mu(df):
    """AUPRC val vòng cuối trung bình qua hạt giống cao nhất; hòa thì mu nhỏ hơn."""
    m = df.groupby("mu").final_val_auprc.mean().reset_index()
    return float(m.sort_values(["final_val_auprc", "mu"], ascending=[False, True]).mu.iloc[0])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "ext.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    a = ap.parse_args()
    cfg = load_config(a.config, a.smoke)
    run, parts = cfg["run"], cfg["parts"]
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    print(describe_test(run))

    for part in a.parts:
        print(f"\n=== {part} ===", flush=True)
        if part in ("mu_tune", "fedprox"):
            p = parts[part]
            if part == "mu_tune":
                path = out / "ext_mu_tune.csv"
                grid = [(float(m), float(p["alpha"]), s) for m, s in product(p["mus"], p["seeds"])]
            else:
                path = out / "ext_fedprox_runs.csv"
                tune = pd.read_csv(out / "ext_mu_tune.csv")
                want = {(float(m), s) for m, s in product(parts["mu_tune"]["mus"], parts["mu_tune"]["seeds"])}
                if set(zip(tune.mu, tune.seed)) != want:
                    raise SystemExit("ext_mu_tune.csv chưa đủ lưới: chạy --parts mu_tune trước")
                mu = pick_mu(tune)
                seeds = p["seeds"] + ([] if np.isclose(mu, p["reuse_mu"]) or a.smoke else p["old_seeds"])
                print(f"mu = {mu:g}, hạt giống {seeds}")
                grid = [(mu, float(al), s) for al, s in product(p["alphas"], seeds)]
            have, jobs = done_ids(path), []
            for mu, al, s in grid:
                c = {**run, "alpha": al, "variant": p["variant"], "seed": s, "strategy": "fedprox", "mu": mu}
                if prepare(c)[2] not in have:
                    jobs.append((f"mu={mu:g} alpha={al:g} seed={s}", job_fl, (c,)))

            def done(res, part=part, path=path):
                row, banks, val = res
                if part == "mu_tune":
                    upsert(path, [{k: row[k] for k in ("mu", "alpha", "variant", "seed", "run_id")} |
                                  {"final_val_auprc": val, "final_test_auprc": row["auprc"]}], MU_COLUMNS)
                else:
                    upsert(path, [row], RUN_COLUMNS)
                    upsert(out / "ext_fedprox_per_bank.csv", banks, BANK_COLUMNS)

            run_jobs(jobs, a.jobs, done)
            if part == "mu_tune":
                t = pd.read_csv(path)
                print(t.groupby("mu").final_val_auprc.agg(["mean", "std", "count"]).to_string())
                print(f"mu đã chọn: {pick_mu(t):g}")
        else:
            p = parts["canary"]
            pilot = out / "ext_canary_pilot.csv"
            path = pilot if part == "canary_pilot" else out / "ext_canary.csv"
            if part == "canary_pilot":
                grid = [("off", p["pilot_seed"], e) for e in p["pilot_epochs"]]
            else:
                t = pd.read_csv(pilot)
                t = t[(t.scope == "pooled") & (t.auc >= p["pilot_auc"])]
                if t.empty:
                    raise SystemExit("Đối chứng dương thất bại ở mọi mức chạy thử: xem EXT_PROTOCOL.md")
                epochs = int(t.local_epochs.min())
                print(f"epoch cục bộ = {epochs}")
                grid = [(m, s, epochs) for m, s in product(p["modes"], p["seeds"])]
            have, jobs = done_ids(path), []
            for m, s, e in grid:
                c = canary_cfg(run, p, m, s, e)
                if canary_id(c, p) not in have:
                    jobs.append((f"canary {m} E={e} seed={s}", job_canary, (c, p, m)))

            def done(res, path=path):
                upsert(path.with_name(path.stem + "_attacks.csv"), res[1], ATTACK_COLUMNS)
                upsert(path, res[0], CANARY_COLUMNS)

            run_jobs(jobs, a.jobs, done)
            t = pd.read_csv(path)
            print(t[t.scope == "pooled"][["mode", "local_epochs", "seed", "auc", "tpr_at_fpr_0.01", "eps_bound",
                                          "eps_lb", "bound_violation", "auprc_global"]].to_string(index=False))


if __name__ == "__main__":
    main()
