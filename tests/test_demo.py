"""website/demo-data.js: the demo must reproduce the AUPRC values in results/."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_demo as bd  # noqa: E402


def test_demo_reproduces_results():
    d = json.loads(bd.OUT.read_text(encoding="utf-8").removeprefix("window.DEMO=").rstrip(";\n"))
    x = np.frombuffer(base64.b64decode(d["x"]), "<f2").reshape(d["n"], 30).astype("f4")
    w = np.frombuffer(base64.b64decode(d["w"]), "<f4").reshape(len(d["models"]), -1)
    y = np.zeros(d["n"], int)
    y[d["fraud"]] = 1
    res = pd.concat([pd.read_csv(ROOT / "results" / f"{n}_runs.csv") for n in ("e1_ext_repro", "e3_v2")])
    res = res.drop_duplicates("run_id").set_index("run_id").auprc
    assert len(d["models"]) == 65 and y.sum() == 95
    for m, v in zip(d["models"], w):
        assert abs(res[m["run"]] - m["auprc"]) < 1e-5
        assert abs(average_precision_score(y, bd.predict(v, x)) - m["auprc"]) < bd.TOL, m
