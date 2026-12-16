"""E3 v1, kiểm tra phụ: vì sao lần kiểm tra eps = 1 lúc tinh chỉnh (seed 99, delta 1e-5) đạt 0,63
còn lưới chính v1 (seed 0–4, delta 1e-6) chỉ đạt 0,19? Chạy chéo seed và delta, cùng cấu hình v1
(C = 1, lr = 1e-3, batch 512, 100 vòng, alpha = 1, min20). KHÔNG thuộc kết quả chính, không dùng
để chọn gì. Kết quả: results/e3_v1_delta_probe.csv (mục "Lệch giữa tinh chỉnh và lưới chính"
trong docs/E3_REPORT.md).

    python scripts/delta_probe.py --jobs 3
    python scripts/delta_probe.py --cases 0:1e-5 3:1e-5 99:1e-6
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from config import load_config  # noqa: E402
from run_e3 import job, mode_cfg  # noqa: E402

V1 = {"rounds": 100, "max_grad_norm": 1.0, "lr": 1e-3, "batch_size": 512}


def probe(case):
    seed, delta = case
    run = load_config(ROOT / "configs" / "e3_v1.yaml")["run"] | {"alpha": 1.0, "variant": "min20", "seed": seed}
    res, _ = job(mode_cfg(run, 1.0, V1, delta), None)
    h = {r["round"]: r["test_auprc"] for r in res["history"]}
    plan = res["dp"]["plan"]
    return {"alpha": 1.0, "variant": "min20", "seed": seed, "target_epsilon": 1.0,
            "max_grad_norm": V1["max_grad_norm"], "lr": V1["lr"], "batch_size": V1["batch_size"],
            "delta": delta, "final_round_auprc": res["row"]["final_round_auprc"],
            "auprc_round50": h[50], "sigma_min": min(p["sigma"] for p in plan.values()),
            "sigma_max": max(p["sigma"] for p in plan.values()),
            "n_max": max(p["n"] for p in plan.values()), "n_min": min(p["n"] for p in plan.values())}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["0:1e-5", "3:1e-5", "99:1e-6"], metavar="SEED:DELTA")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "e3_v1_delta_probe.csv"))
    a = ap.parse_args()
    cases = [(int(s), float(d)) for s, d in (c.split(":") for c in a.cases)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(probe, cases))
    df = pd.DataFrame(rows).sort_values("seed")
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
