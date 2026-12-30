"""E6, vòng lặp tham gia: ngân hàng hết lợi thì rời, liên minh còn lại train lại, lặp tới khi không ai rời.

    python src/run_e6_loop.py --smoke
    python src/run_e6_loop.py --parts nodp             # không train: E5 đã có giá trị của cả 32 liên minh
    python src/run_e6_loop.py --parts dp --jobs 5      # train các liên minh con mà vòng lặp đi tới, rồi mô phỏng
    python src/run_e6_loop.py --parts check --jobs 2   # chạy lại vài liên minh đủ 5 ngân hàng, đối chiếu với E3 v2

run_e6.py hỏi từng ngân hàng một lần, với giả định cả 5 cùng ở lại. Ở đây câu trả lời làm liên minh đổi:

  Vòng tham gia t = 1, 2, ...: liên minh S (bắt đầu từ cả 5) train FL ở một mức ε chung, được v(S, ε) = AUPRC test
  toàn cục ở vòng FL cuối. Mỗi ngân hàng i trong S tính
      U_i = v(S, ε) - local_i - c(ε; k)
  và RỜI khi U_i <= theta (ngưỡng rời, mặc định 0). Đã rời thì không quay lại. Còn ít hơn 2 ngân hàng thì liên minh
  tan rã. Dừng khi không ai rời. Vòng tham gia khác vòng FL (100 hoặc 300 vòng bên trong mỗi lần train).

Sau vòng tham gia thứ nhất, số ngân hàng ở lại đúng bằng số cặp U > 0 của run_e6.py ở cùng ε ("tĩnh").
Mọi thành viên nhận cùng một mô hình và được chấm trên cùng một test, nên trong một vòng ai rời chỉ phụ thuộc local_i:
ngân hàng tự train tốt nhất luôn rời trước. Vì vậy mỗi (alpha, seed, ε) chỉ đi qua vài liên minh lồng nhau, và phần DP
chỉ cần train đúng các liên minh đó thay vì 31 liên minh.

Phần:
  nodp   ε = ∞, v(S) từ results/e5_coalitions.csv (FedAvg 100 vòng, cấu hình E1), alpha = 100, 1, 0.1. Chi phí = k ở cả 3
         dạng. Thêm độ nhạy theo ngưỡng rời, thứ tự rời, mốc local; và liệt kê mọi liên minh ổn định.
  dp     ε trong lưới E6 và ε = ∞, cấu hình E3 v2 (300 vòng FL), alpha = 1, 0.1. v(cả 5) lấy từ E3 v2; liên minh con thì
         train, lưu từng lần vào results/e6_loop_runs.csv (schema chuẩn). Bị ngắt thì chạy lại, lần đã xong được bỏ qua.
  check  train lại vài ô đủ 5 ngân hàng của E3 v2 trên máy này, ghi results/e6_loop_repro_check.csv.

Ghi: results/e6_loop.csv (mỗi đường đi một dòng), e6_loop_summary.csv (cộng qua seed), e6_loop_best_eps.csv (liên minh
chọn ε chung tốt nhất), e6_loop_stable.csv (liên minh ổn định), e6_loop_exits.csv (AUPRC trước và sau mỗi lần rời).
Báo cáo: docs/E6_LOOP_REPORT.md. Hình và bảng cho bài: scripts/paper_figures.py, scripts/export_tables.py (e6_loop).
"""
import argparse
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

import privacy_cost as pc
from config import load_config
from data import ROOT, describe_test
from fed import prepare
from records import RUN_COLUMNS, upsert
from run_e3 import check_delta, chosen_cfg, config_delta, job, mode_cfg

ALL = frozenset(range(5))
COST = {"linear": pc.cost_linear, "log": pc.cost_log, "saturating": pc.cost_saturating}
NO_DP = "off_same_cfg"          # mode không DP, cùng cấu hình 300 vòng với E3 v2
ANY = "any"                     # ε = ∞: chi phí = k ở cả 3 dạng, nên chỉ ghi một dòng
# mốc local -> cột của results/local_baseline_by_bank.csv (tên mốc như BASELINES của run_e6.py)
LOCAL_COL = {"ep100": "mlp_ep100_global", "ep300": "mlp_ep300_global", "xgb_local": "xgboost_global",
             "local_best": "local_best_global", "e5_single": "e5_single_global", "earlystop": "mlp_earlystop_global"}
MAIN = "ep100"
KEY = ["part", "baseline", "order", "theta", "alpha", "eps", "cost_form", "k"]


# ---------------------------------------------------------------- mô hình
def simulate(value, local, cost, theta=0.0, order="simultaneous", max_rounds=10, min_members=2):
    """Danh sách liên minh đi qua, bắt đầu từ mọi ngân hàng trong `local`; phần tử cuối là liên minh ổn định
    (frozenset() nếu tan rã). value(S) -> v(S) (có thể ném NeedRun); local: {ngân hàng: AUPRC tự train}."""
    if order not in ("simultaneous", "sequential"):
        raise ValueError(f"order={order!r} không hợp lệ")
    path = [frozenset(local)]
    for _ in range(max_rounds):
        S = path[-1]
        if not S:
            return path
        v = value(S)
        U = {i: v - local[i] - cost for i in S}
        out = [i for i in S if U[i] <= theta]
        if not out:
            return path
        if order == "sequential":
            out = [min(out, key=lambda i: (U[i], i))]
        rest = S - set(out)
        path.append(rest if len(rest) >= min_members else frozenset())
    if path[-1]:
        raise RuntimeError(f"Chưa ổn định sau {max_rounds} vòng tham gia")
    return path


def stable_coalitions(value, local, cost, theta=0.0, min_members=2):
    """(ổn định trong, ổn định cả hai chiều). Ổn định trong: mọi thành viên có U > theta. Thêm chiều ngoài: không
    ngân hàng nào ở ngoài có U > theta nếu một mình nó vào thêm. Cần value(S) của mọi liên minh."""
    banks = frozenset(local)
    inner, both = [], []
    for n in range(min_members, len(banks) + 1):
        for c in combinations(sorted(banks), n):
            S = frozenset(c)
            if all(value(S) - local[i] - cost > theta for i in S):
                inner.append(S)
                if all(value(S | {j}) - local[j] - cost <= theta for j in banks - S):
                    both.append(S)
    return inner, both


def text(S):
    return "|".join(map(str, sorted(S))) if S else "-"


def path_row(path, value, local, cost, theta):
    """Các cột kết quả của một đường đi."""
    v0, last = value(path[0]), path[-1]
    n = int(sum(v0 - local[i] - cost > theta for i in path[0]))
    vf = value(last) if last else np.nan
    return {"n_static": n, "n_final": len(last), "n_rounds": len(path) - 1, "v_full": v0, "v_final": vf,
            "sum_U_final": sum(vf - local[i] - cost for i in last) if last else 0.0,
            "final_banks": text(last), "path": ">".join(map(text, path)),
            "v_path": ">".join(f"{value(S):.6f}" if S else "-" for S in path)}


# ---------------------------------------------------------------- dữ liệu vào
def local_table(baseline):
    """{(alpha, seed): {ngân hàng: AUPRC tự train trên test toàn cục}} của ULB min20."""
    d = pd.read_csv(ROOT / "results" / "local_baseline_by_bank.csv")
    d = d[(d.dataset == "ulb") & (d.variant == "min20")]
    out = {}
    for a, s, b, x in zip(d.alpha, d.seed, d.bank_id, d[LOCAL_COL[baseline]]):
        out.setdefault((float(a), int(s)), {})[int(b)] = float(x)
    assert len(out) == 15 and all(set(v) == ALL for v in out.values()), "thiếu mốc local"
    return out


def e5_values():
    """{(alpha, seed): {liên minh: v}} từ E5: FedAvg 100 vòng, không DP, đủ 32 liên minh."""
    c = pd.read_csv(ROOT / "results" / "e5_coalitions.csv", dtype={"banks": str}, keep_default_na=False)
    c = c[c.variant == "min20"]
    out = {}
    for a, s, b, x in zip(c.alpha, c.seed, c.banks, pd.to_numeric(c.final_round_auprc)):
        S = frozenset(int(i) for i in b.split("|")) if b else frozenset()
        out.setdefault((float(a), int(s)), {})[S] = float(x)
    assert all(len(v) == 32 for v in out.values()), "E5 thiếu liên minh"
    return out


class NeedRun(Exception):
    """Vòng lặp đi tới một liên minh chưa có giá trị; key = (alpha, seed, mode, liên minh)."""

    def __init__(self, key):
        super().__init__(key)
        self.key = key


class DPValues:
    """v(S, ε) ở cấu hình E3 v2. Đủ 5 ngân hàng: lấy của E3 v2; liên minh con: results/e6_loop_runs.csv, tra theo
    run_id (băm từ toàn bộ config), nên lần chạy khác cấu hình không bao giờ bị dùng nhầm."""

    def __init__(self, cfg, static, out):
        self.run, self.delta = cfg["run"], config_delta(cfg)
        self.chosen = chosen_cfg(cfg, ROOT / "results")
        self.path = out / "e6_loop_runs.csv"
        g = pd.read_csv(ROOT / static["source"]).assign(mode=lambda x: x["mode"].astype(str))
        self.full = {(float(a), int(s), m): float(x.fl_auprc_global.iloc[0])
                     for (a, s, m), x in g.groupby(["alpha", "seed", "mode"])}
        self.full_id = {(float(a), int(s), m): x.run_id.iloc[0] for (a, s, m), x in g.groupby(["alpha", "seed", "mode"])}
        self.local = {(float(a), int(s)): {int(b): float(x) for b, x in zip(d.bank_id, d.local_auprc_global)}
                      for (a, s), d in g[g["mode"] == NO_DP].groupby(["alpha", "seed"])}
        self.runs = {}
        if self.path.exists():
            r = pd.read_csv(self.path)
            self.runs = dict(zip(r.run_id, r.auprc.astype(float)))
        self.run_id = lru_cache(None)(lambda a, s, m, S: prepare(self.config(a, s, m, S))[2])

    def config(self, alpha, seed, mode, S=None):
        """Config của một liên minh; S=None là cả 5 ngân hàng, đúng config của E3 v2 (cùng run_id)."""
        base = self.run | {"alpha": alpha, "variant": "min20", "seed": seed}
        cfg = (base | {k: self.chosen[k] for k in ("rounds", "lr", "batch_size")} if mode == NO_DP
               else mode_cfg(base, mode, self.chosen, self.delta))
        return cfg if S is None else cfg | {"client_ids": sorted(S), "n_bootstrap": 1}  # không cần CI theo ngân hàng

    def value(self, alpha, seed, mode):
        def v(S):
            if S == ALL:
                return self.full[alpha, seed, mode]
            rid = self.run_id(alpha, seed, mode, S)
            if rid not in self.runs:
                raise NeedRun((alpha, seed, mode, S))
            return self.runs[rid]
        return v

    def save(self, row):
        upsert(self.path, [row], RUN_COLUMNS)
        self.runs[row["run_id"]] = float(row["auprc"])


# ---------------------------------------------------------------- các phần
def costs(static):
    """[(dạng, k)] với hàm chi phí đã đặt eps_cap như run_e6.py."""
    pc.EPS_MAX = float(static["eps_cap"])
    return list(product([f for f in COST if f in static["cost_forms"]], static["k_grid"]))


def cost_of(form, eps, k):
    return float(k) if np.isinf(eps) else float(COST[form](eps, k))


def nodp_part(cfg, static):
    """Phần không DP: mọi mốc local, thứ tự rời và ngưỡng rời; kèm các liên minh ổn định (mốc chính)."""
    lp, val = cfg["loop"], e5_values()
    rows, stable = [], []
    settings = [(b, lp["order"], lp["theta"]) for b in LOCAL_COL]
    settings += [(MAIN, "sequential", lp["theta"])]
    settings += [(MAIN, lp["order"], t) for t in lp["theta_grid"] if t != lp["theta"]]
    for baseline, order, theta in settings:
        loc = local_table(baseline)
        for a, s, k in product(map(float, lp["alphas_nodp"]), lp["seeds"], static["k_grid"]):
            v, L = val[a, s].__getitem__, loc[a, s]
            path = simulate(v, L, float(k), theta, order, lp["max_rounds"], lp["min_members"])
            rows.append({"part": "nodp", "baseline": baseline, "order": order, "theta": theta, "alpha": a, "seed": s,
                         "eps": np.inf, "cost_form": ANY, "k": k} | path_row(path, v, L, float(k), theta))
            if (baseline, order, theta) == (MAIN, lp["order"], lp["theta"]):
                inner, both = stable_coalitions(v, L, float(k), theta, lp["min_members"])
                big = max(inner, key=lambda S: (len(S), v(S)), default=frozenset())
                stable.append({"alpha": a, "seed": s, "k": k, "n_inner_stable": len(inner), "n_both_stable": len(both),
                               "largest_inner": text(big), "largest_inner_size": len(big),
                               "largest_both_size": max(map(len, both), default=0),
                               "loop_final": text(path[-1]), "loop_final_size": len(path[-1]),
                               "loop_final_both_stable": path[-1] in both})
    return pd.DataFrame(rows), pd.DataFrame(stable)


def dp_cells(cfg, static, val):
    lp = cfg["loop"]
    modes = [f"{e:g}" for e in lp.get("eps", static["eps"])] + ([NO_DP] if lp.get("no_dp", True) else [])
    for a, s, m in product(map(float, lp["alphas_dp"]), lp["seeds"], modes):
        eps = np.inf if m == NO_DP else float(m)
        grid = [(ANY, k) for k in static["k_grid"]] if np.isinf(eps) else costs(static)
        for form, k in grid:
            yield a, s, m, eps, form, k, cost_of(form, eps, k)


def dp_paths(cfg, static, val):
    """(các dòng kết quả, tập liên minh còn thiếu giá trị)."""
    lp, rows, need = cfg["loop"], [], set()
    for a, s, m, eps, form, k, c in dp_cells(cfg, static, val):
        v, L = val.value(a, s, m), val.local[a, s]
        try:
            path = simulate(v, L, c, lp["theta"], lp["order"], lp["max_rounds"], lp["min_members"])
        except NeedRun as e:
            need.add(e.key)
            continue
        rows.append({"part": "dp", "baseline": MAIN, "order": lp["order"], "theta": lp["theta"], "alpha": a, "seed": s,
                     "eps": eps, "cost_form": form, "k": k} | path_row(path, v, L, c, lp["theta"]))
    return rows, need


def train_needed(cfg, static, val, jobs):
    """Train mọi liên minh mà vòng lặp cần. Mỗi lần xong một liên minh thì mô phỏng lại để biết liên minh kế tiếp."""
    _, need = dp_paths(cfg, static, val)
    if not need:
        print("Không thiếu liên minh nào, không train.")
        return
    print(describe_test(cfg["run"]))
    print(f"{len(need)} liên minh cần train ngay; các liên minh nhỏ hơn lộ dần sau mỗi lần chạy", flush=True)
    t0, sent, n = time.time(), set(), 0
    with ProcessPoolExecutor(jobs) as ex:
        futs = {}

        def submit(keys):
            for key in sorted(keys - sent, key=lambda x: (x[2] != NO_DP, -len(x[3]), x[0], x[1], x[2], text(x[3]))):
                sent.add(key)
                futs[ex.submit(job, val.config(*key), None)] = key

        submit(need)
        while futs:
            done, _ = wait(futs, return_when=FIRST_COMPLETED)
            for f in done:
                a, s, m, S = futs.pop(f)
                res, warns = f.result()
                check_delta(res, val.delta)
                val.save(res["row"])
                n += 1
                print(f"[{n}/{len(sent)} {(time.time() - t0) / 60:.1f} phút] alpha={a:g} seed={s} mode={m} banks={text(S)}: "
                      f"{res['row']['auprc']:.4f}, eps {res['row']['eps_actual_max']:.3g}, "
                      f"{res['sec_per_round']:.2f} s/vòng", flush=True)
                for w in warns:
                    print("   CẢNH BÁO", w, flush=True)
            submit(dp_paths(cfg, static, val)[1])


def repro_check(cfg, val, out, jobs, cells):
    """Chạy lại vài ô đủ 5 ngân hàng của E3 v2 trên máy này: v(cả 5) và v(liên minh con) phải so được với nhau."""
    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        futs = {ex.submit(job, val.config(*c), None): c for c in cells}
        for f, (a, s, m) in futs.items():
            res, _ = f.result()
            row = res["row"]
            assert row["run_id"] == val.full_id[a, s, m], "config khác E3 v2"
            rows.append({"run_id": row["run_id"], "alpha": a, "seed": s, "mode": m, "auprc_e3_v2": val.full[a, s, m],
                         "auprc_rerun": row["auprc"], "diff": row["auprc"] - val.full[a, s, m]})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "e6_loop_repro_check.csv", index=False)


# ---------------------------------------------------------------- tổng hợp
def summarize(d):
    """Cộng qua seed. n_pairs = 5 ngân hàng x số seed."""
    g = d.groupby(KEY, sort=False)
    s = g.agg(n_seeds=("seed", "size"), n_static=("n_static", "sum"), n_final=("n_final", "sum"),
              n_dissolved=("n_final", lambda x: int((x == 0).sum())), mean_rounds=("n_rounds", "mean"),
              max_rounds=("n_rounds", "max"), v_full_mean=("v_full", "mean"), v_final_mean=("v_final", "mean"))
    s.insert(1, "n_pairs", s.n_seeds * len(ALL))
    return s.reset_index()


def exit_effects(d):
    """Mỗi lần rời khác nhau (liên minh S -> S nhỏ hơn, chưa tan rã) một dòng, với AUPRC của mô hình chung trước và sau."""
    rows = []
    for r in d.itertuples():
        S, v = r.path.split(">"), r.v_path.split(">")
        rows += [{"part": r.part, "alpha": r.alpha, "seed": r.seed, "eps": r.eps, "from": a, "to": b, "n_left": a.count("|") - b.count("|"),
                  "v_from": float(x), "v_to": float(y), "dv": float(y) - float(x)}
                 for a, b, x, y in zip(S, S[1:], v, v[1:]) if b != "-"]
    return pd.DataFrame(rows).drop_duplicates(["part", "alpha", "seed", "eps", "from", "to"]).reset_index(drop=True)


def best_common_eps(d, static):
    """Mỗi (alpha, seed, dạng chi phí, k): ε CHUNG cho liên minh cuối đông nhất (hoà: tổng U lớn hơn, rồi ε nhỏ hơn).
    n_static_best là số cặp tham gia của run_e6.py, nơi mỗi ngân hàng được chọn ε riêng cho mình."""
    d = d[d.part == "dp"]
    inf = d[np.isinf(d.eps)]
    forms = [f for f in COST if f in static["cost_forms"]]
    full = pd.concat([d[~np.isinf(d.eps)]] + [inf.assign(cost_form=f) for f in forms], ignore_index=True)
    full = full.sort_values(["n_final", "sum_U_final", "eps"], ascending=[False, False, True])
    top = full.groupby(["alpha", "seed", "cost_form", "k"], as_index=False).first()
    rows = []
    for (a, form, k), g in top.groupby(["alpha", "cost_form", "k"]):
        alive = g[g.n_final > 0]
        rows.append({"alpha": a, "cost_form": form, "k": k, "n_pairs": len(g) * len(ALL), "n_final": int(g.n_final.sum()),
                     "n_dissolved": int((g.n_final == 0).sum()), "n_seeds": len(g),
                     "eps_chosen": " ".join("inf" if np.isinf(e) else f"{e:g}" for e in alive.sort_values("seed").eps)})
    out = pd.DataFrame(rows)
    b = pd.read_csv(ROOT / "results" / "e6_best_choice.csv")[["alpha", "cost_form", "k", "n_join"]]
    return out.merge(b.rename(columns={"n_join": "n_static_best"}), on=["alpha", "cost_form", "k"], how="left")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "e6_loop.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--parts", nargs="+", choices=["nodp", "dp", "check"], default=["nodp", "dp"])
    a = ap.parse_args()
    cfg = load_config(a.config, a.smoke)
    static = load_config(Path(a.config).parent / cfg["static"])
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    pc.EPS_MAX = float(static["eps_cap"])

    if "check" in a.parts:
        val = DPValues(cfg, static, out)
        repro_check(cfg, val, out, a.jobs, [(1.0, 0, NO_DP), (0.1, 1, NO_DP), (1.0, 0, "8"), (0.1, 1, "4")])
    if set(a.parts) == {"check"}:
        return

    frames = []
    if "nodp" in a.parts:
        d, stable = nodp_part(cfg, static)
        stable.to_csv(out / "e6_loop_stable.csv", index=False)
        frames.append(d)
    if "dp" in a.parts:
        val = DPValues(cfg, static, out)
        train_needed(cfg, static, val, a.jobs)
        rows, need = dp_paths(cfg, static, val)
        assert not need, need
        frames.append(pd.DataFrame(rows))
    new = pd.concat(frames, ignore_index=True)
    path = out / "e6_loop.csv"
    if path.exists() and set(a.parts) & {"nodp", "dp"} != {"nodp", "dp"}:   # chạy một phần: giữ phần kia
        old = pd.read_csv(path)
        new = pd.concat([old[~old.part.isin(new.part.unique())], new], ignore_index=True)
    new = new.sort_values(["part"], ascending=False, kind="stable")          # nodp trước, dp sau
    new.to_csv(path, index=False)
    s = summarize(new)
    s.to_csv(out / "e6_loop_summary.csv", index=False)

    is_main = lambda x: (x.baseline == MAIN) & (x.order == cfg["loop"]["order"]) & (x.theta == cfg["loop"]["theta"])  # noqa: E731
    main_rows, ex = s[is_main(s)], exit_effects(new[is_main(new)])
    ex.to_csv(out / "e6_loop_exits.csv", index=False)
    for part, g in main_rows.groupby("part", sort=False):
        print(f"\n{part}: số ngân hàng còn lại, tĩnh -> sau vòng lặp (trên {g.n_pairs.iloc[0]}); số seed tan rã")
        g = g.assign(x=[f"{i}->{j} ({x}/{n})" for i, j, x, n in zip(g.n_static, g.n_final, g.n_dissolved, g.n_seeds)])
        print(g.pivot(index=["alpha", "cost_form", "eps"], columns="k", values="x").to_string())
    sens = s[(s.part == "nodp") & s.k.isin([0.05, 0.1])]
    if len(sens):
        print("\nĐộ nhạy, không DP: tĩnh -> sau vòng lặp")
        sens = sens.assign(x=[f"{i}->{j}" for i, j in zip(sens.n_static, sens.n_final)])
        print(sens.pivot(index=["baseline", "order", "theta"], columns=["k", "alpha"], values="x").to_string())
    print("\nMỗi lần có ngân hàng rời (không tính tan rã), AUPRC của mô hình chung thay đổi:")
    print(ex.groupby(["part", "alpha"], sort=False).dv.agg(n="size", n_giam=lambda x: int((x < 0).sum()), trung_binh="mean",
                                                           thap_nhat="min", cao_nhat="max").round(3).to_string())
    if "dp" in set(new.part):
        b = best_common_eps(new, static)
        b.to_csv(out / "e6_loop_best_eps.csv", index=False)
        print("\nLiên minh chọn ε chung tốt nhất, so với run_e6.py (mỗi ngân hàng tự chọn ε):")
        print(b.to_string(index=False))
    print("\nĐã ghi", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
