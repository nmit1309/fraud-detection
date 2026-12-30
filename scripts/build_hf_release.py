"""Build the two HuggingFace folders in release/build/ (not committed):  python scripts/build_hf_release.py [dataset] [models]

dataset/  transactions, fixed global test set and bank partitions (min20) of ULB and Sparkov
models/   final-round FedAvg weights as safetensors, with index.csv; every model is scored again on the
          global test set and must match the AUPRC in results/ (tolerance 1e-6), otherwise the script stops
The cards are release/huggingface/{dataset,model}/README.md. Upload commands: release/README.md.
"""
import json
import shutil
import struct
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from config import load_config  # noqa: E402
from data import LABEL, ROOT, features, load_dataset, load_splits, resolve_test_index  # noqa: E402
from fed import prepare  # noqa: E402
from models import MLP, predict_mlp  # noqa: E402

OUT, CARDS, CK, RES = ROOT / "release" / "build", ROOT / "release" / "huggingface", ROOT / "checkpoints", ROOT / "results"
DATA = {"ulb": ("e1.yaml", range(10)), "sparkov": ("e1_sparkov.yaml", range(5))}
ALPHAS = (100, 1, 0.1)
# (dataset, results file, checkpoint folder)
MODELS = [("ulb", "e1_ext_repro", "e1_ext_repro"), ("ulb", "e1_ext", "e1_ext"), ("ulb", "e3_v2", "e3_v2"),
          ("sparkov", "e1_sparkov", "e1_sparkov"), ("sparkov", "e3_sparkov", "e3_sparkov")]
INDEX = ["file", "dataset", "alpha", "seed", "rounds", "dp_mode", "target_epsilon", "delta", "max_grad_norm",
         "auprc_global_test", "run_id"]


def fresh(name):
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)  # only ever holds files written by this script
    d.mkdir(parents=True)
    return d


def run_cfg(base, alpha, seed):
    return prepare({**load_config(ROOT / "configs" / base)["run"], "alpha": float(alpha), "variant": "min20", "seed": seed})[0]


def build_dataset():
    out = fresh("dataset")
    shutil.copy(CARDS / "dataset" / "README.md", out)
    for ds, (base, seeds) in DATA.items():
        (out / ds / "partitions").mkdir(parents=True)
        cfg = run_cfg(base, 1, 0)
        df, test = load_dataset(cfg), resolve_test_index(cfg)
        t = df.rename_axis("row_id").reset_index()
        t["is_global_test"] = t.row_id.isin(test)
        t.to_parquet(out / ds / "transactions.parquet", index=False)
        for al in ALPHAS:
            rows = []
            for s in seeds:
                splits, _ = load_splits(run_cfg(base, al, s))
                part = pd.concat([pd.DataFrame({"seed": s, "bank_id": b, "split": k, "row_id": d.index.to_numpy()})
                                  for b in sorted(splits) for k, d in splits[b].items()])
                assert part.row_id.is_unique and len(part) == len(df) - len(test)
                assert not part.row_id.isin(test).any()
                rows.append(part)
            p = pd.concat(rows).astype({"seed": "int8", "bank_id": "int8", "split": "category"})
            p.to_parquet(out / ds / "partitions" / f"alpha_{al}.parquet", index=False)
        print(ds, len(t), "transactions,", int(t[LABEL].sum()), "frauds; partitions for", len(ALPHAS) * len(seeds), "settings")


def save_safetensors(state, meta, path):
    """Minimal writer for the safetensors format (float32 only), so that no extra package is needed."""
    head, blobs, pos = {"__metadata__": {k: str(v) for k, v in meta.items()}}, [], 0
    for k, v in state.items():
        raw = v.detach().cpu().numpy().astype("<f4").tobytes()
        head[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [pos, pos + len(raw)]}
        blobs.append(raw)
        pos += len(raw)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def build_models():
    out, rows = fresh("models"), []
    shutil.copy(CARDS / "model" / "README.md", out)
    test = {}
    for ds, (base, _) in DATA.items():
        cfg = run_cfg(base, 1, 0)
        test[ds] = features(load_dataset(cfg).loc[resolve_test_index(cfg)])
    for ds, csv, folder in MODELS:
        r = pd.read_csv(RES / f"{csv}_runs.csv")
        for q in r[(r.setting == "fedavg") & (r.variant == "min20")].itertuples():
            ck = torch.load(CK / folder / f"{q.run_id}.pt", weights_only=False)
            cfg = ck["config"]
            x, y = test[ds]
            m = MLP(x.shape[1])
            m.load_state_dict(ck["state_dict"])
            got = average_precision_score(y, predict_mlp(m, x))
            if abs(got - q.auprc) > 1e-6:
                raise SystemExit(f"{q.run_id}: AUPRC {got} != {q.auprc} in results/{csv}_runs.csv")
            mode = cfg.get("dp_mode", "off")
            tag = f"eps{cfg['target_epsilon']:g}" if mode == "dp" else {"off": "nodp", "clip_only": "clip"}[mode]
            name = f"{ds}/alpha_{q.alpha:g}/{tag}_r{cfg['rounds']}_seed{q.seed}.safetensors"
            row = {"file": name, "dataset": ds, "alpha": q.alpha, "seed": q.seed, "rounds": cfg["rounds"], "dp_mode": mode,
                   "target_epsilon": cfg["target_epsilon"] if mode == "dp" else None,
                   "delta": cfg["delta"] if mode == "dp" else None,
                   "max_grad_norm": cfg["max_grad_norm"] if mode != "off" else None,
                   "auprc_global_test": got, "run_id": q.run_id}
            old = next((o for o in rows if o["file"] == name), None)
            if old:  # the 100-round no-DP reference appears in two result files
                assert old["auprc_global_test"] == got, name
                continue
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            save_safetensors(ck["state_dict"], {k: v for k, v in row.items() if v is not None and k != "file"}, out / name)
            rows.append(row)
    pd.DataFrame(rows, columns=INDEX).to_csv(out / "index.csv", index=False)
    print(len(rows), "models, all AUPRC match results/")
    print(pd.DataFrame(rows).groupby(["dataset", "alpha", "rounds", "dp_mode"]).size().to_string())


if __name__ == "__main__":
    want = sys.argv[1:] or ["dataset", "models"]
    if "dataset" in want:
        build_dataset()
    if "models" in want:
        build_models()
