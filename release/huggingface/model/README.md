---
license: cc-by-4.0
tags: [fraud-detection, federated-learning, differential-privacy, tabular-classification]
library_name: pytorch
pipeline_tag: tabular-classification
---

# Federated card-fraud models (FedAvg, with and without DP-SGD)

180 final-round models from the paper *Is Private Federated Fraud Detection Worth Joining?* ([PDF](https://github.com/nmit1309/fraud-detection/blob/master/paper_en/main.pdf), [code](https://github.com/nmit1309/fraud-detection), [live demo](https://huggingface.co/spaces/nmit1309/federated-fraud-demo)). Each is a small multilayer perceptron trained by five simulated banks with FedAvg.

- **Research only.** These models reproduce the paper. They are not meant for decisions about real payments.
- **Models without DP leak membership information.** Our attacks detect it. The training data are public, so publishing the weights exposes no private records.

## Files

`index.csv` lists every model with dataset, α, seed, rounds, privacy setting and AUPRC on the global test set. File names follow `{dataset}/alpha_{α}/{nodp|clip|eps…}_r{rounds}_seed{seed}.safetensors`.

| Dataset | Without DP | With DP-SGD |
|---|---|---|
| ULB | 100 rounds: α = 100, 1, 0.1, seeds 0–9. 300 rounds: α = 1, 0.1, seeds 0–4 | α = 1, 0.1; ε = 8, 4, 2, 1, 0.5 and clipping only; seeds 0–4 |
| Sparkov | 100 and 300 rounds: α = 100, 1, 0.1, seeds 0–4 | α = 1, 0.1; ε = 8, 4, 2, 1 and clipping only; seeds 0–4 |

## Use

```python
import numpy as np, torch
from safetensors.torch import load_file
from torch import nn

state = load_file("ulb/alpha_1/eps8_r300_seed0.safetensors")
n_in = state["net.0.weight"].shape[1]                 # 30 for ULB, 23 for Sparkov
net = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
net.load_state_dict({k.removeprefix("net."): v for k, v in state.items()})
# x: float32 tensor of shape (rows, n_in)
# fraud_probability = torch.sigmoid(net(x)).squeeze(1)
```

ULB inputs, in this order: `Time` as `(Time % 86400) / 86400`, `V1` to `V28` unchanged, `Amount` as `log1p(Amount) / 10`. The Sparkov features in our [dataset repository](https://huggingface.co/datasets/nmit1309/federated-fraud-partitions) are ready to use.

## Training

One local epoch per round, Adam with learning rate 1e-3, batch 512. DP-SGD uses clipping norm 3, Poisson sampling, δ = 1e-6 and one Rényi accountant per bank over all 300 rounds. ε protects a single transaction, not a customer. The noise came from a seeded generator so that runs can be repeated, so these weights show the behaviour of DP training but should not be treated as a private release.

## Results

On ULB with α = 1 and 300 rounds, AUPRC is 0.766 without DP and 0.719, 0.701 and 0.683 at ε = 8, 4 and 2 (mean of 5 seeds). Local MLPs reach 0.716 and local XGBoost 0.754. Some models at small ε failed to learn; they are included because the paper counts them.

## Licence

The weights are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code in the GitHub repository is under the MIT licence.
