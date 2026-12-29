"""E6, vòng lặp tham gia với cấu hình DP v3. Phân tích BỔ SUNG: bản chính vẫn là run_e6_loop.py với E3 v2.

    python src/run_e6_loop_v3.py --smoke --jobs 2
    python src/run_e6_loop_v3.py --parts check --jobs 4   # chạy lại vài ô đủ 5 ngân hàng của v3, đối chiếu ext3_dp_runs.csv
    python src/run_e6_loop_v3.py --jobs 5                 # train các liên minh con mà vòng lặp đi tới, rồi mô phỏng

Luật rời, mốc local (MLP 100 epoch), chi phí c(ε; k) và lưới k giống hệt run_e6_loop.py; chỉ v(S, ε) đổi sang v3
(q = 0,1 ở mọi ngân hàng, 100 vòng, SGD; run_ext3.py). v(cả 5) lấy từ results/ext3_dp_runs.csv; liên minh con train ở
đây với đúng config đó, chỉ khác client_ids. ε = 8, 4, 2 (v3 không chạy ε <= 1), không có dòng ε = ∞.
Hạt giống 0–4 đặt cạnh v2 được; 5–9 chỉ v3 có, nên luôn báo riêng.

Ghi: results/e6_loop_v3_runs.csv (mỗi lần train một dòng, chạy lại thì bỏ qua), e6_loop_v3.csv (mỗi đường đi một dòng),
e6_loop_v3_summary.csv (cộng qua hạt giống), e6_loop_v3_exits.csv, e6_loop_v3_repro_check.csv.
Báo cáo: docs/E6_LOOP_V3_REPORT.md. Không ghi đè file nào của run_e6_loop.py hay run_ext3.py.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd

import run_e6_loop as L
from config import load_config
from data import ROOT
from fed import prepare
from records import upsert
from run_e3 import job
from run_ext3 import dp_cfg, pick

RES = ROOT / "results"
SEED_GROUPS = {"0-4": range(5), "5-9": range(5, 10), "0-9": range(10)}
# như ext3_dp_runs.csv: có sample_rate, không có batch_size (v3 không dùng batch cố định)
COLUMNS = ["run_id", "alpha", "variant", "seed", "client_ids", "target_epsilon", "eps_actual_max", "delta", "optimizer", "lr",
           "sample_rate", "rounds", "max_grad_norm", "n_fraud_train", "auprc"]


def local_mlp():
    """{(alpha, seed): {ngân hàng: AUPRC test toàn cục của MLP local 100 epoch}}, ULB min20, hạt giống 0–9."""
    d = pd.concat([pd.read_csv(RES / f) for f in ("e1_local_ep100_runs.csv", "e1_local_ep100_ext_runs.csv")])
    d, out = d[d.variant == "min20"], {}
    for a, s, b, x in zip(d.alpha, d.seed, d.bank, d.auprc):
        out.setdefault((float(a), int(s)), {})[int(b)] = float(x)
    assert len(out) == 30 and all(set(v) == L.ALL for v in out.values()), "thiếu mốc local"
    return out


class V3Values(L.DPValues):
    """v(S, ε) ở cấu hình v3. Như DPValues: liên minh con tra theo run_id, nên không bao giờ dùng nhầm lần chạy v2."""

    def __init__(self, ext3, out, rounds=None):
        (self.opt, self.lr, kind), _, _ = pick(pd.read_csv(RES / "ext3_dp_tune.csv"), ext3["parts"]["tune"])
        if kind != "last":
            raise NotImplementedError("v3 dùng mô hình trung bình: phải train với Averager")
        self.run, self.dp = ext3["run"], ext3["dp"] | ({"rounds": rounds} if rounds else {})
        self.delta, self.path = float(self.dp["delta"]), out / "e6_loop_v3_runs.csv"
        r = pd.read_csv(RES / "ext3_dp_runs.csv")
        key = [(float(a), int(s), f"{e:g}") for a, s, e in zip(r.alpha, r.seed, r.target_epsilon)]
        self.full, self.full_id = dict(zip(key, map(float, r.test_last))), dict(zip(key, r.run_id))
        self.local = local_mlp()
        self.runs = {}
        if self.path.exists():
            d = pd.read_csv(self.path)
            self.runs = dict(zip(d.run_id, d.auprc.astype(float)))
        self.run_id = lru_cache(None)(lambda a, s, m, S: prepare(self.config(a, s, m, S))[2])

    def config(self, alpha, seed, mode, S=None):
        """S=None: cả 5 ngân hàng, đúng config của ext3 (cùng run_id)."""
        cfg = dp_cfg(self.run, self.dp, alpha, "min20", seed, mode, self.opt, self.lr)
        return cfg if S is None else cfg | {"client_ids": sorted(S), "n_bootstrap": 1}

    def save(self, row):
        upsert(self.path, [{k: row[k] for k in COLUMNS if k in row} | {"sample_rate": self.dp["sample_rate"]}], COLUMNS)
        self.runs[row["run_id"]] = float(row["auprc"])


def repro_check(val, cells, out, jobs):
    """v(cả 5) train trên máy của ext3, v(liên minh con) train ở đây: chạy lại vài ô để biết hai máy cho cùng số."""
    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        futs = {(float(a), int(s), f"{e:g}"): ex.submit(job, val.config(a, s, e), None) for a, s, e in cells}
        for (a, s, m), f in futs.items():
            res = f.result()[0]
            row, old = res["row"], val.full[a, s, m]
            rows.append({"run_id": row["run_id"], "alpha": a, "seed": s, "target_epsilon": float(m), "auprc_ext3": old,
                         "auprc_rerun": row["auprc"], "diff": row["auprc"] - old})
            print(rows[-1], f"{res['sec_per_round']:.2f} s/vòng", "" if row["run_id"] == val.full_id[a, s, m] else "KHÁC CONFIG",
                  flush=True)
    pd.DataFrame(rows).to_csv(out / "e6_loop_v3_repro_check.csv", index=False)


def add_kept(ex):
    """Thêm rows_kept, fraud_kept: liên minh sau khi có người rời còn giữ bao nhiêu phần số dòng và số ca gian lận (tập train)."""
    runs, bank = (pd.concat([pd.read_csv(RES / f"e1_local_ep100{x}_{t}.csv") for x in ("", "_ext")]) for t in ("runs", "per_bank"))
    d = runs[runs.variant == "min20"].merge(bank[["run_id", "n_train"]], on="run_id", validate="one_to_one")
    for col, name in (("n_train", "rows_kept"), ("n_fraud_train", "fraud_kept")):
        size = {(a, s, str(b)): n for a, s, b, n in zip(d.alpha, d.seed, d.bank, d[col])}
        total = lambda a, s, S: sum(size[a, s, b] for b in S.split("|"))
        ex[name] = [total(a, s, new) / total(a, s, old) for a, s, old, new in zip(ex.alpha, ex.seed, ex["from"], ex["to"])]
    return ex


def summarize(d):
    """L.summarize cho từng nhóm hạt giống có đủ trong d."""
    parts = []
    for name, seeds in SEED_GROUPS.items():
        g = d[d.seed.isin(seeds)]
        if g.seed.nunique() == len(seeds):
            s = L.summarize(g)
            s.insert(0, "seeds", name)
            parts.append(s)
    return pd.concat(parts, ignore_index=True) if parts else L.summarize(d).assign(seeds="smoke")


def show(s, form):
    """Bảng "hỏi một lần -> sau vòng lặp (số hạt giống tan rã)" theo alpha, ε, k ở một dạng chi phí; v2 cạnh v3."""
    v2 = pd.read_csv(RES / "e6_loop_summary.csv")
    v2 = v2[(v2.part == "dp") & v2.eps.isin(s.eps.unique()) & v2.alpha.isin(s.alpha.unique())].assign(seeds="v2, 0-4")
    d = pd.concat([v2, s.assign(seeds="v3, " + s.seeds)])
    d = d[d.cost_form == form]
    d = d.assign(x=[f"{i}->{j} ({x}/{n})" for i, j, x, n in zip(d.n_static, d.n_final, d.n_dissolved, d.n_seeds)])
    return d.pivot(index=["alpha", "eps", "seeds"], columns="k", values="x").sort_index(ascending=[True, False, True])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "e6_loop_v3.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--parts", nargs="+", choices=["check", "loop"], default=["loop"])
    a = ap.parse_args()
    cfg, here = load_config(a.config, a.smoke), Path(a.config).parent
    static, ext3 = load_config(here / cfg["static"]), load_config(here / cfg["dp_source"])
    out = RES / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    L.pc.EPS_MAX = float(static["eps_cap"])
    val = V3Values(ext3, out, cfg.get("rounds"))

    if "check" in a.parts:
        repro_check(val, cfg["check"], out, a.jobs)
    if "loop" not in a.parts:
        return
    L.train_needed(cfg, static, val, a.jobs)
    rows, need = L.dp_paths(cfg, static, val)
    assert not need, need
    d = pd.DataFrame(rows).assign(part="dp_v3")
    d.to_csv(out / "e6_loop_v3.csv", index=False)
    s, ex = summarize(d), L.exit_effects(d)
    ex = add_kept(ex) if len(ex) else ex
    s.to_csv(out / "e6_loop_v3_summary.csv", index=False)
    ex.to_csv(out / "e6_loop_v3_exits.csv", index=False)
    print("\nSố ngân hàng còn lại, hỏi một lần -> sau vòng lặp; trong ngoặc: số hạt giống tan rã")
    for form in s.cost_form.unique():
        print(f"\n{form}\n{show(s, form).to_string()}")
    if len(ex):
        print("\nMỗi lần có ngân hàng rời (không tính tan rã), AUPRC của mô hình chung thay đổi (dv); phần số dòng và số ca gian "
              "lận còn giữ được (trung bình):")
        for by in (["alpha", "eps"], ["alpha"]):
            print(ex.groupby(by).agg(n=("dv", "size"), n_giam=("dv", lambda x: int((x < 0).sum())), dv=("dv", "mean"),
                                     dv_min=("dv", "min"), dv_max=("dv", "max"), rows_kept=("rows_kept", "mean"),
                                     fraud_kept=("fraud_kept", "mean")).round(3).to_string())
    print("\nĐã ghi", (out / "e6_loop_v3.csv").relative_to(ROOT))


if __name__ == "__main__":
    main()
