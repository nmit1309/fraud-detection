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
configs/e1.yaml                     mọi cấu hình của E1
src/run_e1.py, report_e1.py         chạy E1 và lập bảng kết quả
src/fed.py                          run_federated(config) -> dict, engine loop / flower
data/global_test_idx.npy            test toàn cục cố định (20%, split_seed 2026), index dòng trong CSV gốc
results/legacy/                     kết quả E1 cũ (test toàn cục đổi theo seed, không so sánh trực tiếp được)
```

Các file trong `data/partitions/ulb/` và hình phân vùng do notebook 02 tạo theo cách chia **cũ** (trước khi tách test toàn cục). Mã thí nghiệm không dùng chúng.

## Chạy lại
```bash
cd notebooks
python -m nbconvert --to notebook --execute --inplace 01_eda_ulb.ipynb 02_dirichlet_partition.ipynb
```

## E1
```bash
python -m pytest tests -q
python src/run_e1.py --smoke          # 2 vòng, 1 seed, ghi vào results/smoke/
python src/run_e1.py --jobs 5         # chạy thật
python src/report_e1.py
```
Kết quả: `results/e1_runs.csv` (mỗi lần chạy một dòng), `e1_per_bank.csv`, `e1_history.csv`, nối với nhau bằng `run_id`. Checkpoint mô hình cuối nằm trong `checkpoints/`. Ngân hàng đánh số 0–4 ở mọi nơi. Xem thêm [LIMITATIONS.md](LIMITATIONS.md).
