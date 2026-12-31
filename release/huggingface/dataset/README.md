---
license: [odbl, cc0-1.0]
task_categories: [tabular-classification]
tags: [fraud-detection, federated-learning, differential-privacy, tabular]
pretty_name: Federated card-fraud partitions (ULB and Sparkov)
size_categories: [100K<n<1M]
configs:
- config_name: ulb_transactions
  data_files: ulb/transactions.parquet
- config_name: ulb_partitions
  data_files:
  - {split: alpha_100, path: ulb/partitions/alpha_100.parquet}
  - {split: alpha_1, path: ulb/partitions/alpha_1.parquet}
  - {split: alpha_0_1, path: ulb/partitions/alpha_0.1.parquet}
- config_name: sparkov_transactions
  data_files: sparkov/transactions.parquet
- config_name: sparkov_partitions
  data_files:
  - {split: alpha_100, path: sparkov/partitions/alpha_100.parquet}
  - {split: alpha_1, path: sparkov/partitions/alpha_1.parquet}
  - {split: alpha_0_1, path: sparkov/partitions/alpha_0.1.parquet}
---

# Federated card-fraud partitions (ULB and Sparkov)

Two public card-fraud datasets, each split over five simulated banks, as used in the paper *Is Private Federated Fraud Detection Worth Joining?* ([PDF](https://github.com/nmit1309/fraud-detection/blob/master/paper_en/main.pdf), [code](https://github.com/nmit1309/fraud-detection), [live demo](https://huggingface.co/spaces/nmit1309/federated-fraud-demo)). The assignment of transactions to banks lets others compare with our results on identical splits.

| | ULB | Sparkov |
|---|---|---|
| Origin | real European card transactions, PCA-transformed by the publishers | simulated |
| Transactions | 283,726 (duplicates removed) | 300,000 (stratified sample) |
| Frauds (`Class` = 1) | 473 | 1,563 |
| Global test set | 56,746 (95 frauds) | 60,000 (313 frauds) |
| Seeds | 0–9 | 0–4 |

## Files

- `*/transactions.parquet`: `row_id`, features, `Class`, `is_global_test`. For ULB, `row_id` is the row number in the original `creditcard.csv` and the features are the original ones. For Sparkov, it is the row number in `fraudTrain.csv` followed by `fraudTest.csv`, and the features are our 23 fixed row-wise features. Card numbers, names and addresses are left out.
- `*/partitions/alpha_{100,1,0.1}.parquet`: `seed`, `bank_id` (0–4), `split` (train, val, test), `row_id`. Smaller α means stronger label skew.

Rows with `is_global_test` belong to no bank. Every bank first receives 20 frauds, and on Sparkov also 5,000 legitimate transactions; the rest follows a Dirichlet distribution per class. Each bank then splits its share 70/15/15.

```python
import pandas as pd
tx = pd.read_parquet("ulb/transactions.parquet").set_index("row_id")
part = pd.read_parquet("ulb/partitions/alpha_1.parquet")
ids = part.query("seed == 0 and bank_id == 2 and split == 'train'").row_id
bank2_train = tx.loc[ids]
```

## Limitations

The banks are simulated: partitioning creates differences in labels and size, not in customers or fraud patterns. The global test set of ULB has only 95 frauds. The random test split of Sparkov shares cardholders with the training data.

## Licences and attribution

- `ulb/` is derived from the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset of the Machine Learning Group, ULB. It is available under the Open Database License (ODbL) 1.0, with contents under the Database Contents License 1.0. Changes: duplicates removed, columns `row_id` and `is_global_test` and the partitions added. This derived database is offered under the same ODbL.
- `sparkov/` is derived from [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) by Kartik Shenoy, CC0.

Please cite the original dataset:

```bibtex
@inproceedings{dalpozzolo2015,
  author    = {Dal Pozzolo, Andrea and Caelen, Olivier and Johnson, Reid A. and Bontempi, Gianluca},
  title     = {Calibrating Probability with Undersampling for Unbalanced Classification},
  booktitle = {2015 IEEE Symposium Series on Computational Intelligence},
  year      = {2015},
  doi       = {10.1109/SSCI.2015.33}
}
```
