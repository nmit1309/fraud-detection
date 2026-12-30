# Federated Fraud Detection (Flower + Opacus)

Bản tiếng Anh, có cả thí nghiệm bổ sung A–J và kết quả 10 seed: [README.md](README.md). Bảng kết quả ở cuối file này là số 5 seed.

Mô phỏng 5 ngân hàng cùng huấn luyện mô hình phát hiện gian lận thẻ tín dụng bằng học liên kết (FedAvg, FedProx), có differential privacy (DP-SGD, Opacus). Dữ liệu chia Dirichlet (α = 100 / 1 / 0,1), seed 0–4, bản `min20` là bản chính. Thí nghiệm E1–E6 trên ULB, E1 và E3 rút gọn trên Sparkov.

Số liệu dùng trong bài: [docs/MANUSCRIPT_NUMBERS.md](docs/MANUSCRIPT_NUMBERS.md) (mỗi bảng ghi file CSV nguồn). Giới hạn: [LIMITATIONS.md](LIMITATIONS.md).

## Cài đặt (Windows, PowerShell)

```powershell
python -m venv .venv            # Python 3.11
.venv\Scripts\activate
pip install -r requirements-lock.txt   # phiên bản đúng như lúc chạy; requirements.txt là ràng buộc lỏng
$env:PYTHONIOENCODING = "utf-8"        # bắt buộc: script in tiếng Việt, cp1252 sẽ lỗi UnicodeEncodeError
python -m pytest -q
```

Mọi lệnh dưới đây chạy từ gốc repo, trong cùng phiên PowerShell đã đặt `PYTHONIOENCODING`. Không nối lệnh bằng `&&` (PowerShell 5.1 không hỗ trợ).

## Dữ liệu (không đưa lên git, tải về thủ công)

| Dataset | Nguồn | Đặt tại |
|---|---|---|
| ULB Credit Card Fraud (dataset chính) | kaggle.com/datasets/mlg-ulb/creditcardfraud | `creditcard.csv/creditcard.csv` |
| Sparkov (dataset 2) | kaggle.com/datasets/kartik2112/fraud-detection | `data/raw/sparkov/fraudTrain.csv`, `fraudTest.csv` |

Test toàn cục cố định của ULB: `data/global_test_idx.npy` (20 %, `split_seed` 2026, có trong repo). Không ghi đè; nếu tính lại ra khác, code dừng.

## Quy ước chung

- Mỗi thí nghiệm có `configs/eN.yaml` và `src/run_eN.py` với `--smoke` (vài vòng, 1 seed, ghi vào `results/smoke/`) và `--jobs N` (số tiến trình song song). **Luôn chạy `--smoke` trước.**
- Mọi lần chạy có `run_id` băm từ config; chạy lại thì bỏ qua lần chạy đã có trong CSV, nên có thể dừng giữa chừng rồi chạy tiếp.
- Báo cáo mô hình ở **vòng cuối**, AUPRC trên test toàn cục. Kết quả ở `results/` (commit), hình ở `figures/` (PDF + PNG), checkpoint ở `checkpoints/` (không commit; E4 cần checkpoint của E3).
- Mốc MLP local bản chính: **100 epoch cố định, lấy epoch cuối** (`e1_local_ep100`); 300 epoch là độ nhạy; dừng sớm (mốc cũ) chỉ ở phụ lục. "Local chọn theo validation" (mã `local_best`) chọn MLP ep100 hoặc XGBoost theo val của chính ngân hàng; ở ULB nó kém XGBoost local ở α = 100 và α = 1.
- RAM: máy chạy kết quả có 31 GB, 16 luồng. Phần DP (E3, nhất là Sparkov) tốn RAM: dùng `--jobs 6` cho E3 Sparkov phần `main`.

## Thứ tự chạy đủ E1–E6

Phụ thuộc: E1 → E2 → E3 → E4 (cần checkpoint E3); E5 cần E1 (cấu hình); E6 cần E5 và bảng `gain_global` của E3 cho từng mốc; Sparkov độc lập với E2, E4–E6. Thời gian ghi kèm là thời gian thật trên máy trên.

### E1: mốc tập trung, local-only, FedAvg

```powershell
python src/run_e1.py --smoke
python src/run_e1.py --jobs 5                                           # central, local (dừng sớm, phụ lục), FedAvg 100 vòng
python src/run_e1.py --config configs/e1_local_ep100.yaml --smoke
python src/run_e1.py --config configs/e1_local_ep100.yaml --jobs 15     # MLP local bản chính
python src/run_e1.py --config configs/e1_local_ep300.yaml --jobs 15     # độ nhạy
python src/run_e1.py --config configs/e1_local_ep100_adamreset.yaml --jobs 15   # chẩn đoán, phụ lục
python scripts/local_best.py --datasets ulb --jobs 15                  # local chọn theo validation
python src/report_e1.py
```

Kết quả: `results/e1_runs.csv`, `e1_per_bank.csv`, `e1_history.csv` (nối bằng `run_id`), `e1_local_ep100_*.csv`, `e1_local_ep300_*.csv`, `e1_local_best_*.csv`, `e1_summary.csv`, `e1_local_mlp_versions.csv`. MLP tập trung bản chính là bản dừng sớm (`results/legacy/central_mlp_earlystop_e1_runs.csv`).

### E2: FedAvg theo α, FedProx, trọng số uniform

```powershell
python src/run_e2.py --smoke
python src/run_e2.py --jobs 8           # gain, sweep, fedprox, uniform; một phần: --parts fedprox
python src/report_e2.py
python src/report_fl_vs_local.py        # FedAvg / FedProx − mọi mốc local, CI, p, p Holm
```

Kết quả: `results/e2_bank_gain.csv`, `e2_fedprox*.csv`, `e2_drift.csv`, `e2_runs.csv`, `results/fl_vs_local.csv`. Báo cáo: [docs/E2_REPORT.md](docs/E2_REPORT.md).

### E3: FL + DP (v2 là bản chính)

```powershell
python src/run_e3.py --smoke
python src/run_e3.py --parts tune --jobs 12          # chọn cấu hình trên val, seed 97–99
python src/run_e3.py --parts off main --jobs 12      # lưới chính; khoảng vài giờ
python src/report_e3.py
```

Phụ lục v1: `python src/run_e3.py --config configs/e3_v1.yaml --parts tune select check --jobs 12`, `python src/run_e3.py --config configs/e3_v1.yaml --parts main sens --jobs 12`, `python src/report_e3.py --config configs/e3_v1.yaml`, `python scripts/e3_compare_v1_v2.py`.

Kết quả: `results/e3_v2_*.csv`, trong đó `e3_v2_vs_local{,_ep300,_xgb_local,_local_best,_earlystop,_e5_single}.csv` và `e3_v2_bank_gain*.csv` (một hậu tố cho mỗi mốc local). Báo cáo: [docs/E3_REPORT.md](docs/E3_REPORT.md).

### E4: tấn công suy luận thành viên (cần checkpoint E3 v2)

```powershell
python src/run_e4.py --smoke
python src/report_e4.py --smoke
python src/run_e4.py --jobs 8
python src/report_e4.py
```

Báo cáo: [docs/E4_REPORT.md](docs/E4_REPORT.md).

### E5: giá trị liên minh, Shapley

```powershell
python src/run_e5.py --smoke
python src/run_e5.py --jobs 5                     # 32 liên minh x 3 α x 5 seed
python src/report_e3.py                           # chạy lại để có mốc _e5_single (cần e5_coalitions.csv)
python scripts/check_local_vs_e5.py               # đối chiếu MLP local ep100 với v({i})
python scripts/check_local_vs_e5.py --version ep100_adamreset
python scripts/e5_appendix.py                     # phụ lục: người chơi vô dụng, Shapley Monte Carlo
```

### E6: động lực tham gia, free-rider

```powershell
python src/run_e6.py --smoke
foreach ($b in "ep100", "earlystop", "ep300", "xgb_local", "local_best", "e5_single") { python src/run_e6.py --baseline $b }
python scripts/report_e5_e6.py --baseline earlystop   # phải ra đúng số mốc cũ
python scripts/report_e5_e6.py
python scripts/e6_baseline_compare.py
python src/run_e6_loop.py --smoke
python src/run_e6_loop.py --parts nodp                 # vòng lặp tham gia khi không DP, không train
python src/run_e6_loop.py --parts dp --jobs 3          # train các liên minh con mà vòng lặp đi tới
python src/run_e6_loop.py --parts check --jobs 1       # chạy lại 4 ô của E3 v2 để đối chiếu máy
python src/run_e6_loop_v3.py --smoke --jobs 2
python src/run_e6_loop_v3.py --parts check --jobs 4    # chạy lại 4 ô của DP v3 để đối chiếu máy
python src/run_e6_loop_v3.py --jobs 6                  # bổ sung: vòng lặp tham gia với cấu hình DP v3
```

Vòng lặp tham gia (ngân hàng hết lợi rời đi, liên minh còn lại train lại): `results/e6_loop*.csv`, báo cáo [docs/E6_LOOP_REPORT.md](docs/E6_LOOP_REPORT.md). Bổ sung với cấu hình DP v3: `results/e6_loop_v3*.csv`, báo cáo [docs/E6_LOOP_V3_REPORT.md](docs/E6_LOOP_V3_REPORT.md).

Kết quả: `results/e6_*{hậu tố mốc}.csv` (mốc chính ep100 không có hậu tố), gồm `e6_choice_pairs*.csv` (lựa chọn ε của từng cặp ở mỗi k, dạng chi phí), `e6_free_rider*.csv`, `e6_baseline_sensitivity.csv`, `e6_free_rider_old_new.csv`. Báo cáo: [docs/E5_E6_REPORT.md](docs/E5_E6_REPORT.md), [docs/E6_FREE_RIDER_REPORT.md](docs/E6_FREE_RIDER_REPORT.md).

### Dataset 2 (Sparkov): E1 và E3 rút gọn

```powershell
python scripts/prepare_sparkov.py
python src/run_e1.py --config configs/e1_sparkov.yaml --smoke --jobs 12
python src/run_e1.py --config configs/e1_sparkov.yaml --jobs 12
python src/run_e1.py --config configs/e1_sparkov_card.yaml --jobs 10          # kiểm tra rò rỉ theo thẻ
python src/run_e1.py --config configs/e1_sparkov_ep100.yaml --jobs 12         # MLP tập trung trần 100
python src/run_e1.py --config configs/e1_sparkov_local_ep100.yaml --jobs 12   # MLP local bản chính
python src/run_e1.py --config configs/e1_sparkov_local_ep300.yaml --jobs 12
python scripts/local_best.py --datasets sparkov --jobs 15
python scripts/mlp_epochs.py --jobs 12
python src/run_e3.py --config configs/e3_sparkov.yaml --smoke --parts off main --jobs 6
python src/run_e3.py --config configs/e3_sparkov.yaml --parts off --jobs 12
python src/run_e3.py --config configs/e3_sparkov.yaml --parts main --jobs 6   # khoảng 2,5 giờ; 12 tiến trình hết RAM
python src/report_e1_sparkov.py
python src/report_e3.py --config configs/e3_sparkov.yaml
python src/report_dataset2.py
python src/report_fl_vs_local.py
```

Báo cáo: [docs/DATASET2_REPORT.md](docs/DATASET2_REPORT.md).

### Số liệu cho bài và kiểm tra

```powershell
python scripts/manuscript_numbers.py    # ghi docs/MANUSCRIPT_NUMBERS.md, chỉ đọc results/
python scripts/plot_partitions.py       # hình phân vùng, đối chiếu với results/e1_per_bank.csv
python -m pytest -q
```

## Kết quả chính (ULB, min20, AUPRC test toàn cục, mean qua 5 seed)

| | α = 100 | α = 1 | α = 0,1 |
|---|---|---|---|
| MLP local 100 epoch (mốc chính) | 0,744 | 0,716 | 0,685 |
| XGBoost local | 0,779 | 0,754 | 0,667 |
| Local chọn theo validation | 0,775 | 0,743 | 0,715 |
| FedAvg (100 vòng) | 0,806 | 0,782 | 0,741 |
| FedAvg − MLP local 100 epoch [CI 95 %] | +0,062 [0,039; 0,085] | +0,066 [0,034; 0,098] | +0,056 [−0,011; 0,122] |
| FedAvg − XGBoost local (p Holm) | +0,027 (0,20) | +0,028 (0,24) | +0,074 (0,13) |

FedAvg cải thiện so với MLP local cùng kiến trúc; ở phần lớn thiết lập chưa chứng minh được lợi thế so với mô hình local tốt nhất. Với ε hữu hạn (E3 v2), không phát hiện được lợi ích có ý nghĩa thống kê của FL + DP so với MLP local. Chi tiết và mọi số khác: [docs/MANUSCRIPT_NUMBERS.md](docs/MANUSCRIPT_NUMBERS.md).

## Cấu trúc

```
src/data.py, partition.py           nạp dữ liệu, test toàn cục, chia Dirichlet (min20 / pure), train/val/test mỗi ngân hàng
src/fed.py                          run_federated(config) -> dict; engine loop (chính) / flower (phải trùng, có test)
src/dp.py                           DP-SGD (Opacus), accountant RDP cộng dồn qua mọi vòng
src/local_baseline.py               các mốc local (ep100 chính, ep300, earlystop, xgb_local, local_best, e5_single)
src/records.py                      schema CSV (giữ nguyên)
src/run_e{1..6}.py, report_*.py     chạy thí nghiệm, lập bảng và hình
src/sparkov.py                      Sparkov: mẫu con, 23 đặc trưng cố định
scripts/                            phân tích phụ, chỉ đọc CSV hoặc train lại để kiểm tra (xem docstring từng file)
configs/                            mọi cấu hình (inherit: e1.yaml)
docs/                               báo cáo từng thí nghiệm, MANUSCRIPT_NUMBERS.md, HANDOFF_HUNG.md
results/, figures/                  kết quả (commit); results/legacy/ là kết quả E1 cũ, không so trực tiếp được
notebooks/                          EDA (01) và cách chia cũ (02, seed 42; mã thí nghiệm không dùng)
```

Các file trong `data/partitions/ulb/` do notebook 02 tạo theo cách chia **cũ** (seed 42, trước khi tách test toàn cục); mã thí nghiệm không dùng chúng. Hình phân vùng cho bài (`figures/partition_*`) vẽ theo cách chia hiện tại bằng `python scripts/plot_partitions.py`, kèm `results/partition_bank_stats.csv`. Chạy lại notebook: `python -m nbconvert --to notebook --execute --inplace notebooks/01_eda_ulb.ipynb`.
