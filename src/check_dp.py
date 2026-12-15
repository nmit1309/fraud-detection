"""Kiểm tra DP-SGD mức mẫu trước E3 (không chạy lưới epsilon).

Chạy:  python src/check_dp.py [--smoke] [--alpha 1] [--variant min20] [--seed 0] [--clip 1.0]
  a. eps_actual sau vòng cuối trong [0.95, 1] x target, target in {8, 4, 2, 1, 0.5}
  b. epsilon tăng ngặt theo vòng; in bảng theo vòng cho bank 0 (target 4)
  c. tính lại độc lập: RDPAccountant mới với history [(sigma, q, T)], đối chiếu accountant PRV
  d. dp_mode=off trùng FedAvg E1 tới 1e-6 (run_id cũ không đổi); clip_only, C rất lớn gần off
  e. phản ví dụ: reset accountant mỗi vòng -> epsilon bị đếm thiếu
  f. thời gian một vòng: dp so với off
Bảng kế toán (a, c, e) luôn dùng số vòng thật của e1.yaml (100), không cần train. Phần train
thật: --smoke = 2 vòng (sigma tính lại cho 2 vòng); bản đầy đủ = 100 vòng, chỉ target 4.
--clip chỉ là C tạm để kiểm tra; C chính thức chọn trên val ở epsilon = 4 (E3).
Kết quả: results/dp_check_*.csv (smoke: results/smoke/). Lỗi kiểm tra -> mã thoát 1.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

import dp
from config import load_config
from fed import bank_data, prepare, run_federated

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [8, 4, 2, 1, 0.5]
DELTA = 1e-5
FAILED = []


def check(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    if not ok:
        FAILED.append(msg)


def accounting_table(cfg, n_train):
    """a, c, e: kế toán với đúng số vòng của cfg, mô phỏng accountant của run_federated."""
    rows = []
    for t in TARGETS:
        for b, p in dp.plan({**cfg, "target_epsilon": t}, n_train).items():
            per_round = cfg["local_epochs"] * p["steps_per_epoch"]
            acc, reset = dp.RDPAccountant(), None
            for _ in range(cfg["rounds"]):
                dp.account(acc, p["sigma"], p["q"], per_round)
                reset = dp.RDPAccountant()  # BẪY: accountant mới mỗi vòng
                dp.account(reset, p["sigma"], p["q"], per_round)
            hist = [(p["sigma"], p["q"], p["steps"])]
            rows.append({"bank": b, "n_i": p["n"], "q": p["q"], "T": p["steps"], "target": t,
                         "sigma": p["sigma"], "eps_actual": dp.epsilon(acc, DELTA),
                         "eps_rdp_recompute": dp.recompute(hist, DELTA, "rdp"),
                         "eps_prv": dp.recompute(hist, DELTA, "prv"),
                         "eps_reset_each_round": dp.epsilon(reset, DELTA)})
    return pd.DataFrame(rows)


def timed(cfg):
    start = time.perf_counter()
    res = run_federated(cfg)
    return res, (time.perf_counter() - start) / cfg["rounds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--variant", default="min20")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip", type=float, default=1.0, help="C tạm để kiểm tra")
    a = ap.parse_args()
    out = ROOT / "results" / ("smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)

    full = load_config(ROOT / "configs" / "e1.yaml")["run"] | {
        "alpha": a.alpha, "variant": a.variant, "seed": a.seed}
    run = load_config(ROOT / "configs" / "e1.yaml", smoke=a.smoke)["run"] | {
        "alpha": a.alpha, "variant": a.variant, "seed": a.seed, "n_bootstrap": 50}
    dp_over = {"dp": True, "dp_mode": "dp", "max_grad_norm": a.clip, "delta": DELTA}
    cfg_full = prepare(full | dp_over | {"target_epsilon": 4})[0]
    n_train = {b: len(y) for b, (_, y) in bank_data(cfg_full)[0].items()}
    print(f"alpha={a.alpha:g} {a.variant} seed={a.seed}, C={a.clip}, delta={DELTA}, "
          f"batch={cfg_full['batch_size']}, local_epochs={cfg_full['local_epochs']}")

    # ---- a, c, e: kế toán với số vòng thật ----
    print(f"\n[a, c, e] Kế toán với rounds={cfg_full['rounds']} (số vòng thật của E3), không train")
    acc = accounting_table(cfg_full, n_train)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(acc.to_string(index=False))
    acc.to_csv(out / "dp_check_accounting.csv", index=False)
    check(((acc.eps_actual <= acc.target) & (acc.eps_actual >= 0.95 * acc.target)).all(),
          "a. eps_actual trong [0.95, 1] x target cho mọi (bank, target)")
    check(((acc.eps_rdp_recompute - acc.eps_actual).abs() < 1e-9).all(),
          "c. RDPAccountant mới với history [(sigma, q, T)] cho cùng epsilon")
    ratio = acc.eps_prv / acc.eps_actual
    check(((ratio > 0.85) & (ratio <= 1)).all(),
          f"c. PRV chặt hơn RDP một chút: eps_prv / eps_rdp trong [{ratio.min():.3f}, {ratio.max():.3f}]")
    under = acc.eps_reset_each_round / acc.eps_actual
    check((under < 0.25).all(),
          f"e. reset mỗi vòng đếm thiếu: chỉ ra {under.min():.1%}–{under.max():.1%} epsilon thật")

    # ---- train thật qua run_federated ----
    targets = TARGETS if a.smoke else [4]
    print(f"\n[a, b, c] run_federated, rounds={run['rounds']}, engine={run['engine']}")
    rows, times, eps_rounds = [], {}, []
    for t in targets:
        res, sec = timed(run | dp_over | {"target_epsilon": t})
        times[f"dp eps={t:g}"] = sec
        eps_rounds += [h | {"target": t} for h in res["dp"]["eps_history"]]
        for b in res["per_bank"]:
            hist = res["dp"]["accountant_history"][b["bank_id"]]
            rows.append({"bank": b["bank_id"], "n_i": b["n_train"], "target": t,
                         "sigma": b["noise_multiplier"], "T": b["dp_steps"],
                         "eps_actual": b["eps_actual"], "eps_recompute": dp.recompute(hist, DELTA),
                         "auprc_global": res["row"]["auprc"]})
        check(res["row"]["eps_actual_max"] == max(b["eps_actual"] for b in res["per_bank"]),
              f"eps_actual_max = max_i eps_i (target {t:g})")
    e2e = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(e2e.to_string(index=False))
    check(((e2e.eps_actual <= e2e.target) & (e2e.eps_actual >= 0.95 * e2e.target)).all(),
          "a. qua run_federated: eps_actual trong [0.95, 1] x target")
    check(((e2e.eps_recompute - e2e.eps_actual).abs() < 1e-9).all(),
          "c. qua run_federated: tính lại từ history của accountant khớp")
    er = pd.DataFrame(eps_rounds)
    er.to_csv(out / "dp_check_eps_by_round.csv", index=False)
    mono = all((g.sort_values("round").eps.diff().dropna() > 0).all()
               for _, g in er.groupby(["target", "bank_id"]))
    check(mono, "b. epsilon tăng ngặt theo vòng ở mọi (target, bank)")
    b0 = er[(er.target == 4) & (er.bank_id == 0)][["round", "eps"]]
    step = max(1, len(b0) // 10)
    print("\n[b] Epsilon theo vòng, bank 0, target 4:")
    print(pd.concat([b0.iloc[::step], b0.iloc[[-1]]]).drop_duplicates().to_string(index=False))

    # ---- d: off trùng E1; clip_only C lớn gần off ----
    print("\n[d] dp_mode=off so với FedAvg E1")
    e1_runs = pd.read_csv(ROOT / "results" / "e1_runs.csv")
    e1 = e1_runs[(e1_runs.setting == "fedavg") & (e1_runs.alpha == a.alpha)
                 & (e1_runs.variant == a.variant) & (e1_runs.seed == a.seed)].iloc[0]
    check(prepare(full | {"dp_mode": "off"})[2] == e1.run_id, f"run_id không đổi ({e1.run_id})")
    off, times["off"] = timed(run | {"dp_mode": "off"})
    hist = pd.read_csv(ROOT / "results" / "e1_history.csv")
    hist = hist[hist.run_id == e1.run_id].set_index("round")
    diff = max(abs(h[k] - hist.loc[h["round"], k]) for h in off["history"] for k in ("val_auprc", "test_auprc"))
    check(diff < 1e-6, f"off: AUPRC val/test theo vòng 0..{run['rounds']} lệch E1 tối đa {diff:.1e}")
    if not a.smoke:
        d = abs(off["row"]["final_round_auprc"] - e1.final_round_auprc)
        check(d < 1e-6, f"off: AUPRC vòng cuối {off['row']['final_round_auprc']:.6f} lệch E1 {d:.1e}")
    clip, times["clip_only C=1e6"] = timed(run | {"dp_mode": "clip_only", "max_grad_norm": 1e6})
    d = abs(clip["row"]["auprc"] - off["row"]["auprc"])
    check(d < 0.03, f"clip_only C=1e6: AUPRC {clip['row']['auprc']:.4f} vs off "
                    f"{off['row']['auprc']:.4f} (|diff| {d:.4f}, chỉ khác do Poisson sampling)")
    _, times[f"clip_only C={a.clip:g}"] = timed(run | {"dp_mode": "clip_only", "max_grad_norm": a.clip})

    # ---- f: thời gian ----
    print(f"\n[f] Thời gian một vòng (5 ngân hàng, engine {run['engine']}, giây/vòng)")
    tm = pd.DataFrame([{"mode": k, "sec_per_round": v, "x_off": v / times["off"]} for k, v in times.items()])
    print(tm.round(2).to_string(index=False))
    tm.to_csv(out / "dp_check_timing.csv", index=False)

    print(f"\n{'Tất cả kiểm tra đạt.' if not FAILED else f'{len(FAILED)} kiểm tra KHÔNG đạt.'}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
