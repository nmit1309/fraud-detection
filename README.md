# Federated Fraud Detection (Flower + Opacus)

Mô phỏng nhiều ngân hàng cùng huấn luyện mô hình phát hiện gian lận thẻ tín dụng bằng Federated Learning có Differential Privacy.

## Cài đặt
```bash
python -m venv .venv && .venv\Scripts\activate   # Python 3.11
pip install -r requirements.txt
```

## Dữ liệu (không đưa lên git, tải về thủ công)
| Dataset | Nguồn | Đặt tại |
|---|---|---|
| ULB Credit Card Fraud (dataset chính) | kaggle.com/datasets/mlg-ulb/creditcardfraud | `creditcard.csv/creditcard.csv` |
| Sparkov (dataset phụ) | kaggle.com/datasets/kartik2112/fraud-detection | `archive (4)/fraudTrain.csv`, `fraudTest.csv` |

## Cấu trúc
```
src/partition.py                    chia Dirichlet, train/val/test, thống kê, lưu parquet
notebooks/01_eda_ulb.ipynb          EDA ULB + so sánh Sparkov + chốt dataset
notebooks/02_dirichlet_partition.ipynb  chia 5 ngân hàng, alpha = 100 / 1 / 0.1, hai bản, kiểm tra, vẽ hình
data/partitions/ulb/alpha_{a}/bank_{i}/{train,val,test}.parquet        bản pure (Dirichlet thuần)
data/partitions/ulb/alpha_{a}_min20/bank_{i}/{train,val,test}.parquet  bản min20 (>= 20 ca gian lận mỗi ngân hàng)
figures/                            hình cho bài báo (PDF + PNG)
```

## Chạy lại
```bash
cd notebooks
python -m nbconvert --to notebook --execute --inplace 01_eda_ulb.ipynb 02_dirichlet_partition.ipynb
```
