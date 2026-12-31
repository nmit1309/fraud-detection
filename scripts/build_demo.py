"""Build website/demo-data.js, the data of the in-browser demo (website/demo.html):  python scripts/build_demo.py

Needs release/build/ (scripts/build_hf_release.py). Holds the whole ULB global test set (features as float16) and the final
FedAvg weights (float32) of seeds 0-4. Stops if a rounded input changes an AUPRC by more than TOL from results/.
"""
import base64
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
BUILD, OUT = ROOT / "release" / "build", ROOT / "website" / "demo-data.js"
TOL = 2e-3
LAYERS = [(64, 30), (32, 64), (1, 32)]


def read_safetensors(path):
    b = path.read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    head = json.loads(b[8:8 + n])
    head.pop("__metadata__", None)
    return {k: np.frombuffer(b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]], "<f4").reshape(v["shape"])
            for k, v in head.items()}


def flat(w):
    """net.0.weight, net.0.bias, net.2.weight, ... as one vector"""
    assert [w[f"net.{i}.weight"].shape for i in (0, 2, 4)] == LAYERS
    return np.concatenate([w[f"net.{i}.{k}"].ravel() for i in (0, 2, 4) for k in ("weight", "bias")])


def predict(v, x):
    """The same arithmetic as website/demo.html."""
    pos = 0
    for i, (o, n) in enumerate(LAYERS):
        w, pos = v[pos:pos + o * n].reshape(o, n), pos + o * n
        b, pos = v[pos:pos + o], pos + o
        x = x @ w.T + b
        if i < 2:
            x = np.maximum(x, 0)
    return (1 / (1 + np.exp(-x[:, 0].astype("f8")))).astype("f4")


def b64(a):
    return base64.b64encode(a.tobytes()).decode()


def main():
    t = pd.read_parquet(BUILD / "dataset" / "ulb" / "transactions.parquet")
    t = t[t.is_global_test]
    x = np.c_[(t.Time % 86400) / 86400, t[[f"V{i}" for i in range(1, 29)]], np.log1p(t.Amount) / 10].astype("<f2")
    y = t.Class.to_numpy()
    r = pd.read_csv(BUILD / "models" / "index.csv")
    # one round budget per alpha, so that privacy levels are compared like for like
    r = r[(r.dataset == "ulb") & (r.seed < 5) & (r.dp_mode != "clip_only") & (r.rounds == np.where(r.alpha == 100, 100, 300))]
    models, weights = [], []
    for q in r.itertuples():
        v = flat(read_safetensors(BUILD / "models" / q.file))
        got = average_precision_score(y, predict(v, x.astype("f4")))
        if abs(got - q.auprc_global_test) > TOL:
            sys.exit(f"{q.file}: {got} != {q.auprc_global_test}")
        weights.append(v)
        models.append({"alpha": q.alpha, "eps": None if q.dp_mode == "off" else q.target_epsilon, "seed": q.seed,
                       "rounds": q.rounds, "auprc": round(q.auprc_global_test, 6), "run": q.run_id})
    data = {"n": len(y), "fraud": np.flatnonzero(y).tolist(), "models": models,
            "x": b64(x), "w": b64(np.concatenate(weights).astype("<f4"))}
    OUT.write_text("window.DEMO=" + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(len(models), "models,", len(y), "transactions,", round(OUT.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
