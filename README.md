# Is Private Federated Fraud Detection Worth Joining?

Code, configurations and per-run results for the paper *Is Private Federated Fraud Detection Worth Joining? Quality, Measured Leakage and Participation Incentives across Simulated Banks*.

Five simulated banks train a card-fraud detector together with federated learning (FedAvg, FedProx), with and without sample-level differential privacy (DP-SGD). On the same models we measure detection quality, membership leakage and whether each bank would still want to take part.

Vietnamese version: [README.vi.md](README.vi.md). Limitations in detail (Vietnamese): [LIMITATIONS.md](LIMITATIONS.md).

**Authors:** Nguyễn Phương Vy, Lê Anh Minh, Nguyễn Thiện Hùng (College of Technology and Applied Sciences, Foreign Trade University, Hanoi, Vietnam)

## Links

| | |
|---|---|
| Paper (PDF, with author names) | [paper_en/main-authors.pdf](paper_en/main-authors.pdf) |
| Paper (PDF, anonymous version for double-blind review) | [paper_en/main.pdf](paper_en/main.pdf) |
| Paper (LaTeX source, PoPETs 2027 template) | [paper_en/](paper_en/) |
| Website | https://huggingface.co/spaces/nmit1309/federated-fraud-demo (source: [website/](website/)) |
| Dataset and partitions on HuggingFace | https://huggingface.co/datasets/nmit1309/federated-fraud-partitions; card in [release/huggingface/dataset](release/huggingface/dataset/README.md) |
| Model weights on HuggingFace | https://huggingface.co/nmit1309/federated-fraud-models; card in [release/huggingface/model](release/huggingface/model/README.md) |
| Live demo (runs the models in the browser) | [website/demo.html](website/demo.html), rebuilt by `scripts/build_demo.py`; online: the "Live demo" button at https://huggingface.co/spaces/nmit1309/federated-fraud-demo |
| Slide tiến độ 24/12/2026 (progress slides, Vietnamese) | [website/slides.pdf](website/slides.pdf); numbers in the paper are newer |
| ULB dataset | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| Sparkov dataset | https://www.kaggle.com/datasets/kartik2112/fraud-detection |
| Libraries | [PyTorch](https://pytorch.org), [Opacus](https://opacus.ai), [Flower](https://flower.ai), [XGBoost](https://xgboost.readthedocs.io) |

## Main results

AUPRC on a fixed global test set. Smaller α means stronger skew between banks. Differences are paired by seed; *p* is Holm-corrected over the three α levels.

| ULB, no DP, 10 seeds | α = 100 | α = 1 | α = 0.1 |
|---|---|---|---|
| FedAvg − local MLP | +0.062 (p < 0.001) | +0.055 (p < 0.001) | +0.048 (p = 0.023) |
| FedAvg − local XGBoost | +0.022 (p = 0.026) | +0.024 (p = 0.091) | +0.080 (p = 0.012) |
| Federated XGBoost (no DP) − FedAvg | +0.038 (p < 0.001) | +0.060 (p < 0.001) | +0.081 (p < 0.001) |

- The advantage over local XGBoost is not significant on the five new seeds alone and does not replicate on Sparkov.
- With DP, no finite ε from 0.5 to 8 gives a statistically significant gain over local training.
- LiRA detects membership of fraudulent transactions without DP (AUC 0.590). With ε = 8 it falls to 0.531 for an attacker who sees the final model, but we detect no reduction for the server (0.578 and 0.577).
- If the maximum privacy cost is worth 0.1 AUPRC, the coalition dissolves at every α even without DP.

All numbers: [docs/EXT_REPORT.md](docs/EXT_REPORT.md) and [docs/MANUSCRIPT_NUMBERS.md](docs/MANUSCRIPT_NUMBERS.md) (Vietnamese; every table names its CSV in [results/](results/)).

## Replication

### 1. Install

Python 3.11. Commands are for Windows PowerShell, on which all results were produced (CPU only, 16 threads, 31 GB RAM). On Linux or macOS, activate with `source .venv/bin/activate` and use `export PYTHONIOENCODING=utf-8`.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
$env:PYTHONIOENCODING = "utf-8"
python -m pytest -q
```

Do not set `OMP_NUM_THREADS`: XGBoost results change slightly with the number of threads. Tests that need the raw data require step 2 first.

### 2. Data

| Dataset | Size used | Put the files at |
|---|---|---|
| [ULB credit card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (main) | 283,726 transactions after removing duplicates, 473 frauds | `creditcard.csv/creditcard.csv` (a folder with that name) |
| [Sparkov](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (second dataset) | stratified sample of 300,000, 1,563 frauds | `data/raw/sparkov/fraudTrain.csv` and `fraudTest.csv` |

```powershell
python scripts/prepare_sparkov.py
```

The ULB global test set (56,746 transactions, 95 frauds) is fixed in `data/global_test_idx.npy`. The code recomputes it and stops if it differs. The remaining data are split over 5 banks with a Dirichlet distribution per class, α ∈ {100, 1, 0.1}. In the main variant `min20`, every bank first receives 20 frauds.

### 3. Model and hyperparameters

| Component | Setting |
|---|---|
| MLP | 30–64–32–1 (23 inputs on Sparkov), ReLU, no batch normalisation, binary cross-entropy |
| Preprocessing | fixed row-wise map: `log1p(Amount)/10`, time of day in [0, 1), PCA components unchanged |
| FedAvg | 5 banks, all take part in every round, 1 local epoch, Adam, learning rate 1e-3, batch 512, 100 rounds (300 on Sparkov and as the reference for DP) |
| FedProx | as FedAvg, μ = 0.01, chosen on tuning seeds 97–99 |
| DP-SGD, main (v2) | 300 rounds, clipping norm C = 3, Adam, learning rate 1e-3, expected batch 512 (Poisson sampling), δ = 1e-6, ε ∈ {8, 4, 2, 1, 0.5}; one RDP accountant per bank over all rounds |
| DP-SGD, supplementary (v3) | 100 rounds, sampling rate 0.1, C = 3, SGD, learning rate 1, δ = 1e-6, ε ∈ {8, 4, 2} |
| Local MLP | same architecture, exactly 100 epochs, last epoch |
| XGBoost | up to 600 trees, depth 4, learning rate 0.05, subsample 0.8, colsample 0.8, early stopping after 50 rounds on validation AUPRC |
| Seeds | 0–4; 0–9 for the ULB comparisons without DP and for v3; 97–99 only for tuning |
| Evaluation | model of the last round; no selection on test data |

Everything is set in [configs/](configs/). `inherit:` names the parent file.

### 4. Run

Every script has `--smoke` (a short run that writes to `results/smoke/`); try it first. `--jobs` is the number of parallel processes. Runs are deterministic. `run_e1.py` recomputes and overwrites its rows; the `run_ext*.py` scripts skip runs that are already in `results/`.

To check one number without running everything, this repeats FedAvg and local XGBoost for seed 0 at α = 1. FedAvg must give AUPRC 0.7843:

```powershell
python src/run_e1.py --config configs/e1_ext.yaml --alphas 1 --seeds 0 --name e1_check --jobs 2
```

**Quality without DP (E1, E2)**

```powershell
python src/run_e1.py --jobs 5
python src/run_e1.py --config configs/e1_local_ep100.yaml --jobs 15
python src/run_e1.py --config configs/e1_local_ep300.yaml --jobs 15
python scripts/local_best.py --datasets ulb --jobs 15
python src/run_e1.py --config configs/e1_ext.yaml --jobs 6
python src/run_e1.py --config configs/e1_ext.yaml --seeds 0 1 2 3 4 --name e1_ext_repro --jobs 6
python src/run_e1.py --config configs/e1_local_ep100_ext.yaml --jobs 6
python src/run_e1.py --config configs/e1_central_ext.yaml --jobs 6
python src/report_e1.py
python src/run_e2.py --jobs 8
python src/report_e2.py
python src/report_fl_vs_local.py
```

The `e1_ext_repro` run repeats seeds 0–4 to store their checkpoints, which the cost analysis needs.

**DP and membership inference (E3, E4)**

```powershell
python src/run_e3.py --parts tune --jobs 12
python src/run_e3.py --parts off main --jobs 12
python src/report_e3.py
python src/run_e4.py --jobs 8
python src/report_e4.py
```

**Incentives (E5, E6)**

```powershell
python src/run_e5.py --jobs 5
python src/report_e3.py
python scripts/check_local_vs_e5.py
python scripts/e5_appendix.py
foreach ($b in "ep100", "earlystop", "ep300", "xgb_local", "local_best", "e5_single") { python src/run_e6.py --baseline $b }
python scripts/report_e5_e6.py
python scripts/e6_baseline_compare.py
python src/run_e6_loop.py --parts nodp
python src/run_e6_loop.py --parts dp --jobs 3
```

**Second dataset**: see the Sparkov section of [README.vi.md](README.vi.md#dataset-2-sparkov-e1-và-e3-rút-gọn); then

```powershell
python src/run_e4.py --config configs/e4_sparkov.yaml --jobs 6
python src/run_e6.py --config configs/e6_sparkov.yaml
python src/run_e6.py --config configs/e6_sparkov.yaml --baseline xgb_local
```

**Additional experiments** (FedProx, canaries, LiRA, federated XGBoost, cost, DP v3). Their analysis plans were written before the runs: `docs/EXT_PROTOCOL*.md`. LiRA trains hundreds of models; use `--jobs 6` with 31 GB of RAM. `run_e6_loop_v3.py` repeats the participation loop of E6 with DP v3 and needs the output of `run_ext3.py`; report: [docs/E6_LOOP_V3_REPORT.md](docs/E6_LOOP_V3_REPORT.md) (Vietnamese).

```powershell
python src/run_ext.py --jobs 3
python src/run_ext2.py --jobs 6
python src/run_cost.py --jobs 4
python src/run_ext3.py --jobs 6
python src/run_e6_loop_v3.py --jobs 6
python src/report_ext.py
python src/report_ext2.py
python src/report_ext3.py
python scripts/make_ext_report.py
```

**Tables and figures of the paper**

```powershell
python scripts/export_tables.py
python scripts/export_paper_en.py
```

Compile the paper as described in [paper_en/README.md](paper_en/README.md).

## Repository layout

| Path | Content |
|---|---|
| `src/` | data, partitioning, FL loop (`fed.py`), DP-SGD (`dp.py`), attacks (`mia.py`, `lira.py`, `fl_attack.py`), Shapley values, `run_*.py` and `report_*.py` |
| `configs/`, `results/`, `figures/` | settings, per-run CSV files, figures |
| `tests/` | unit tests, and checks that the numbers in the paper occur in the results |
| `paper_en/`, `paper/` | English paper; earlier Vietnamese LaTeX sections |
| `website/`, `poster/`, `release/` | short web version and slides, A0 poster and talk, HuggingFace cards |
| `docs/` | experiment reports and analysis plans (Vietnamese) |

## Citation

```bibtex
@misc{privatefraudfl2026,
  title  = {Is Private Federated Fraud Detection Worth Joining? Quality, Measured Leakage and Participation Incentives across Simulated Banks},
  author = {Nguyen, Phuong Vy and Le, Anh Minh and Nguyen, Thien Hung},
  year   = {2026},
  note   = {Preprint}
}
```

Please also cite the datasets and the methods you use:

- A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. *IEEE SSCI*, 2015. [doi:10.1109/SSCI.2015.33](https://doi.org/10.1109/SSCI.2015.33) (ULB dataset)
- K. Shenoy. Credit Card Transactions Fraud Detection Dataset. Kaggle, 2020. [link](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (Sparkov)
- H. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas. Communication-Efficient Learning of Deep Networks from Decentralized Data. *AISTATS*, 2017. [arXiv:1602.05629](https://arxiv.org/abs/1602.05629) (FedAvg)
- T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, V. Smith. Federated Optimization in Heterogeneous Networks. *MLSys*, 2020. [arXiv:1812.06127](https://arxiv.org/abs/1812.06127) (FedProx)
- M. Abadi et al. Deep Learning with Differential Privacy. *ACM CCS*, 2016. [arXiv:1607.00133](https://arxiv.org/abs/1607.00133) (DP-SGD)
- N. Carlini, S. Chien, M. Nasr, S. Song, A. Terzis, F. Tramèr. Membership Inference Attacks From First Principles. *IEEE S&P*, 2022. [arXiv:2112.03570](https://arxiv.org/abs/2112.03570) (LiRA)

The full list is in [paper_en/references.bib](paper_en/references.bib).

## Licence

The code is under the [MIT licence](LICENSE); the model weights on HuggingFace are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ULB data are under the Open Database License (ODbL) with contents under the Database Contents License; Sparkov is CC0.
