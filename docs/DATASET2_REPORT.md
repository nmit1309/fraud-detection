# Dataset 2: Sparkov (kiểm tra tính khái quát của E1 và E3)

## Tóm tắt (cho Chóc)

1. Trên Sparkov (300 000 giao dịch mô phỏng, 0,52 % gian lận), chúng tôi dùng lại giao thức của ULB gần như nguyên vẹn; hai khác biệt là `min_legit` = 5 000 (tránh ngân hàng gần như toàn gian lận ở α = 0,1; tỉ lệ gian lận lớn nhất của một ngân hàng sau khi chia là 18,9 %) và trần 100 epoch cho MLP tập trung dừng sớm (trần 30 của ULB bị chạm ở hầu hết lần chạy). MLP local, như ULB, là bản 100 epoch cố định (mốc chính từ 23/12/2026; bản dừng sớm ở phụ lục).
2. FedAvg không DP (300 vòng) hơn MLP local 100 epoch ở α = 100 và α = 1 (+0,230 và +0,201, CI > 0), với 25/25 và 23/25 cặp (ngân hàng, seed) có `gain_global` > 0; ở α = 0,1 có 16/25 cặp nhưng không phát hiện được lợi ích có ý nghĩa thống kê (+0,043 [−0,159; +0,245]), vì FedAvg rất bất ổn theo seed. **So với XGBoost local, chưa chứng minh được lợi thế ở mức α nào**: +0,015 [−0,016; +0,045] (α = 100), −0,058 [−0,219; +0,103] (α = 1), −0,235 [−0,467; −0,003] (α = 0,1; p 0,049, p Holm 0,145, nên cũng chưa viết là "thua"). Trên Sparkov, local chọn theo validation chọn XGBoost ở 75/75 ô, nên trùng XGBoost local.
3. Với ε hữu hạn (8, 4, 2, 1), FL + DP không hơn MLP local; trên Sparkov còn kém có ý nghĩa ở mọi ε của cả hai α (CI dưới 0), chỉ 0–5/25 cặp có `gain_global` > 0; hướng kết luận giống ULB, còn mức độ không so sánh được vì cấu hình DP được tinh chỉnh trên ULB và không tinh chỉnh lại cho Sparkov.
4. Chi phí chủ yếu đến từ nhiễu chứ không từ cắt gradient: giữa clip_only và FedAvg không DP không phát hiện được khác biệt có ý nghĩa thống kê, còn thêm nhiễu làm AUPRC giảm 0,22–0,65; khi có nhiễu, gradient của 100 % mẫu gian lận bị cắt từ vòng 100.
5. Rò rỉ theo thẻ ở test ngẫu nhiên là nhỏ (XGBoost thấp hơn 0,004 AUPRC trên test tách theo thẻ), nên dùng test ngẫu nhiên như ULB là chấp nhận được; giới hạn chính là MLP và FedAvg học chậm hơn hẳn trên Sparkov và FedAvg ở α = 0,1 rất bất ổn theo seed.

Trạng thái: **xong cả bốn bước** (0: dữ liệu; 1: E1; 2: E3 rút gọn; 3: tổng hợp). Nhánh `feat/dataset2`.

## Bước 0: dữ liệu

Tái tạo: `python scripts/prepare_sparkov.py` (khoảng 30 giây). Script ghi `results/sparkov_data_stats.csv` và `results/sparkov_partition_stats.csv`. Mã nằm ở `src/sparkov.py`; dataset chọn bằng khoá config `dataset` (OPTIONAL, mặc định `ulb`, nên run_id của ULB không đổi).

### Nguồn và gộp

- Kaggle `kartik2112/fraud-detection`: `fraudTrain.csv` (1 296 675 dòng) và `fraudTest.csv` (555 719 dòng), đặt ở `data/raw/sparkov/` (không commit).
- Gộp theo thứ tự train rồi test, bỏ trùng theo `trans_num`: **không có dòng trùng**, còn 1 852 394 dòng. Index = số thứ tự dòng trong bảng gộp.
- 9 651 ca gian lận (**0,521 %**), **999 thẻ** (`cc_num`), trong đó 976 thẻ có gian lận (trung bình 9,9 ca mỗi thẻ có gian lận). Thời gian từ 01/01/2019 đến 31/12/2020.
- Đây là **dữ liệu mô phỏng** (sinh bằng công cụ Sparkov), không phải giao dịch thật. ULB là dữ liệu thật đã PCA.

### Mẫu con

- 300 000 dòng, lấy mẫu phân tầng theo nhãn, seed 2026 (`data/sparkov/subsample_idx.npy`).
- 1 563 ca gian lận (0,521 %, giống tỉ lệ gốc), 983 thẻ (801 thẻ có gian lận).

### Đặc trưng (23 cột, chỉ biến đổi cố định theo từng dòng)

| Đặc trưng | Công thức |
|---|---|
| `amt_log` | log1p(amt) / 10 |
| `hour_sin`, `hour_cos` | sin, cos(2π·h/24), h = giờ + phút/60 + giây/3600 của `trans_date_trans_time` |
| `dow_sin`, `dow_cos` | sin, cos(2π·d/7), d = thứ trong tuần (thứ Hai = 0) |
| `age` | (năm giao dịch − năm sinh trong `dob`) / 100 |
| `dist` | haversine((lat, long), (merch_lat, merch_long)), R = 6 371 km, chia 500 km |
| `city_pop_log` | log1p(city_pop) / 15 |
| `gender_m` | 1 nếu M, 0 nếu F |
| `cat_*` (14 cột) | one-hot `category` theo danh sách viết cứng: entertainment, food_dining, gas_transport, grocery_net, grocery_pos, health_fitness, home, kids_pets, misc_net, misc_pos, personal_care, shopping_net, shopping_pos, travel. Giá trị ngoài danh sách thì báo lỗi. |

Bỏ: first, last, street, city, state, zip, job, cc_num, trans_num, merchant, unix_time, dob gốc, lat/long gốc, merch_lat/merch_long gốc. Mọi đặc trưng nằm trong [−1; 1]. Không có mean/std tính từ dữ liệu (giống `preprocessing: fixed` của ULB). Cache đặc trưng của mẫu con: `data/sparkov/features_v1.parquet` (không commit, tạo lại tự động).

Ghi chú: `dist` gần như giống hệt giữa hai lớp (trung bình 0,152 ở cả hai), vì Sparkov sinh vị trí cửa hàng ngẫu nhiên quanh chủ thẻ. Tín hiệu chính nằm ở số tiền, giờ và loại giao dịch.

### Test toàn cục

| Bản | Số dòng | Gian lận | Số thẻ | Thẻ cũng có ở phần còn lại | File |
|---|---|---|---|---|---|
| Ngẫu nhiên phân tầng 20 %, split_seed 2026 (**bản chính**) | 60 000 | 313 | 934 | 927 | `data/sparkov/global_test_idx.npy` |
| Tách theo thẻ (GroupShuffleSplit theo `cc_num`, 20 % số thẻ, seed 2026), **chỉ để đo rò rỉ** | 62 193 | 320 | 197 | 0 | `data/sparkov/global_test_idx_card.npy` |

Test của Sparkov có 313 ca gian lận, so với 95 của ULB. Ở bản ngẫu nhiên, 927/934 thẻ trong test cũng xuất hiện ở phần train, nên có thể có rò rỉ theo chủ thẻ (tuổi, giới tính, dân số thành phố gần như định danh được chủ thẻ). Bước 1 sẽ đo điều này.

### Phân vùng Dirichlet

Dùng `src/partition.py` như ULB (5 ngân hàng, `min_size` 1000, `min20` giữ 20 ca gian lận mỗi ngân hàng). Phân vùng cuối cùng dùng `min_legit` = 5 000 (mục dưới). Phân vùng seed 0 lưu ở `data/partitions/sparkov/alpha_{a}[_min20]/bank_{i}/`; mã thí nghiệm tính lại bằng `data.load_splits`. Thống kê đủ mọi seed: `results/sparkov_partition_stats.csv`.

**Đối chiếu, KHÔNG dùng: min_legit = 0.** Seed 0, mỗi ngân hàng (train + val + test): số mẫu / số ca gian lận.

| variant | α | ngân hàng 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| min20 | 100 | 39 713 / 252 | 58 028 / 233 | 41 171 / 275 | 48 962 / 259 | 52 126 / 231 |
| min20 | 1 | 105 680 / 44 | 25 458 / 355 | 6 783 / 306 | 94 199 / 302 | 7 880 / 243 |
| min20 | 0,1 | 63 600 / 20 | 2 204 / 127 | 161 215 / 20 | **1 062 / 1 062** | 11 919 / 21 |
| pure | 100 | 39 714 / 253 | 58 026 / 231 | 41 173 / 277 | 48 963 / 260 | 52 124 / 229 |
| pure | 1 | 105 662 / 26 | 25 468 / 365 | 6 787 / 310 | 94 204 / 307 | 7 879 / 242 |
| pure | 0,1 | 63 580 / 0 | 2 193 / 116 | 161 195 / 0 | **1 133 / 1 133** | 11 899 / 1 |

Khoảng qua seed 0–4 (theo ngân hàng), min_legit = 0:

| variant | α | số mẫu nhỏ nhất – lớn nhất | gian lận nhỏ nhất – lớn nhất | gian lận trong test riêng, nhỏ nhất |
|---|---|---|---|---|
| min20 | 100 | 39 713 – 58 028 | 217 – 303 | 33 |
| min20 | 1 | 2 680 – 202 295 | 23 – 616 | 3 |
| min20 | 0,1 | 1 062 – 222 421 | 20 – 1 157 | 3 |
| pure | 100 | 39 714 – 58 026 | 214 – 307 | 32 |
| pure | 1 | 2 677 – 202 288 | 3 – 648 | 0 |
| pure | 0,1 | 1 133 – 222 492 | 0 – 1 236 | 0 |

**Phân vùng cuối cùng dùng `min_legit` = 5 000; xem mục "`min_legit`" ngay dưới.** Hai bảng trên là phân vùng *không* giữ sẵn (min_legit = 0), để đối chiếu.

### `min_legit`: khác biệt so với giao thức ULB

**Lý do.** Sparkov có nhiều ca gian lận hơn ULB khoảng 3 lần (khoảng 1 250 ca trong phần train, ULB khoảng 390). Vì vậy phép chia Dirichlet theo nhãn ở α = 0,1 tạo ra các ngân hàng gần như toàn gian lận: seed 0 có ngân hàng 3 với 1 062 mẫu, 100 % gian lận; seed 1 có ngân hàng 2 với 98 % gian lận (16 giao dịch hợp lệ trong train). ULB không gặp vì không đủ gian lận để lấp một ngân hàng 1 000 mẫu.

**Cách sửa.** Trước khi chia Dirichlet, mỗi ngân hàng được giữ sẵn `min_legit` giao dịch hợp lệ, giống cách `min20` giữ 20 ca gian lận (dùng `min_per_class` có sẵn trong `partition.py`). Áp cho cả min20 và pure của Sparkov. Khoá `min_legit` nằm trong `config.OPTIONAL` (mặc định 0), nên ULB và run_id của ULB không đổi.

**Chọn giá trị** (quy tắc định trước, chỉ dựa trên kích thước phân vùng, không nhìn kết quả mô hình): giá trị nhỏ nhất trong {1 000; 5 000} sao cho mọi ngân hàng ở α = 0,1, seed 0–4, có tỉ lệ gian lận trong train ≤ 20 %. Tái tạo: `python scripts/sparkov_min_legit_check.py` → `results/sparkov_min_legit_check.csv`.

| min_legit | variant | α = 0,1: tỉ lệ gian lận train lớn nhất | α = 0,1: số hợp lệ nhỏ nhất của một ngân hàng | % hợp lệ bị giữ sẵn | Đạt (≤ 20 %) |
|---|---|---|---|---|---|
| 0 | min20 | 100 % | 0 | 0 % | không |
| 0 | pure | 100 % | 0 | 0 % | không |
| 1 000 | min20 | 53,7 % | 1 000 | 2,1 % | không |
| 1 000 | pure | 55,4 % | 1 000 | 2,1 % | không |
| **5 000** | **min20** | **18,9 %** | **5 000** | **10,5 %** | **có** |
| **5 000** | **pure** | **19,9 %** | **5 000** | **10,5 %** | **có** |

% giữ sẵn = 5 × min_legit / 238 750 giao dịch hợp lệ ngoài test toàn cục. **Chốt `min_legit` = 5 000**; tỉ lệ gian lận train lớn nhất sau khi chia: 18,9 % (min20), 19,9 % (pure).

**Ảnh hưởng ở α = 1 và α = 100** (so với min_legit = 0, cùng seed và ngân hàng):

| α | variant | tỉ lệ gian lận train lớn nhất: 0 → 5 000 | số hợp lệ nhỏ nhất: 0 → 5 000 | số ca gian lận mỗi ngân hàng | chênh kích thước ngân hàng lớn nhất |
|---|---|---|---|---|---|
| 1 | min20 | 9,3 % → 4,5 % | 2 465 → 7 207 | không đổi | +177 % (ngân hàng nhỏ nhất) |
| 1 | pure | 9,6 % → 4,6 % | 2 465 → 7 207 | không đổi | +177 % |
| 100 | min20 | 0,67 % → 0,66 % | 39 461 → 40 329 | không đổi | 2,2 % |
| 100 | pure | 0,67 % → 0,66 % | 39 461 → 40 329 | không đổi | 2,2 % |

- α = 100: gần như không đổi.
- **α = 1: thay đổi rõ** ở các ngân hàng nhỏ. Số ca gian lận giữ nguyên, nhưng ngân hàng nhỏ nhất có thêm khoảng 5 000 giao dịch hợp lệ, nên độ lệch về kích thước và về tỉ lệ gian lận giảm. Kết quả Sparkov ở α = 1 vì vậy ứng với một phân vùng ít lệch hơn ULB cùng α.
- α = 0,1: phân vùng khác hẳn bản không giữ sẵn (đây là mục đích). Một phần chênh lệch đến từ việc bản min_legit = 0 phải lấy mẫu lại Dirichlet nhiều lần để đạt `min_size` = 1 000; với min_legit = 5 000, lần lấy đầu tiên đã đạt.

### Phân vùng cuối cùng (min_legit = 5 000)

Seed 0, mỗi ngân hàng (train + val + test): số mẫu / số ca gian lận (`results/sparkov_partition_stats.csv`).

| variant | α | ngân hàng 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| min20 | 100 | 40 581 / 252 | 56 976 / 233 | 41 888 / 275 | 48 863 / 259 | 51 692 / 231 |
| min20 | 1 | 99 619 / 44 | 27 829 / 355 | 11 105 / 306 | 89 366 / 302 | 12 081 / 243 |
| min20 | 0,1 | 218 273 / 20 | 5 099 / 98 | 6 334 / 863 | 5 044 / 20 | 5 250 / 249 |
| pure | 100 | 40 582 / 253 | 56 974 / 231 | 41 890 / 277 | 48 864 / 260 | 51 690 / 229 |
| pure | 1 | 99 601 / 26 | 27 839 / 365 | 11 109 / 307 | 89 371 / 307 | 12 080 / 242 |
| pure | 0,1 | 218 253 / 0 | 5 086 / 85 | 6 388 / 917 | 5 024 / 0 | 5 249 / 248 |

Khoảng qua seed 0–4 (theo ngân hàng):

| variant | α | số mẫu nhỏ nhất – lớn nhất | gian lận nhỏ nhất – lớn nhất | gian lận trong test riêng, nhỏ nhất |
|---|---|---|---|---|
| min20 | 100 | 40 581 – 56 976 | 217 – 303 | 33 |
| min20 | 1 | 7 422 – 186 130 | 23 – 616 | 3 |
| min20 | 0,1 | 5 020 – 218 334 | 20 – 1 164 | 3 |
| pure | 100 | 40 582 – 56 974 | 214 – 307 | 32 |
| pure | 1 | 7 419 – 186 123 | 3 – 648 | 0 |
| pure | 0,1 | 5 000 – 218 322 | 0 – 1 243 | 0 |

### Ước lượng thời gian

Đo trực tiếp (6 vòng DP, σ = 2, C = 3, batch 512, 1 luồng, máy rảnh; không phải thí nghiệm, không ghi kết quả): Sparkov 1,72 s/vòng (α = 1) và 1,67 s/vòng (α = 0,1); ULB cùng cấu hình 1,51 s/vòng. **Một lần chạy DP 300 vòng ≈ 8,5 phút** khi chạy riêng.

- Bước 2: 6 mức (off 300 vòng, clip-only, ε = 8, 4, 2, 1) × 2 α × 5 seed = 60 lần chạy. Với 12 tiến trình song song trên 16 luồng logic, giả sử mỗi lần chạy chậm đi 1,5–2 lần: khoảng 5 đợt × 13–17 phút ≈ **1–1,5 giờ**. Off nhanh hơn DP, nên đây là cận trên.
- Bước 1 (E1): 90 job (central, local, FedAvg 100 vòng không DP), cộng 10 lần kiểm tra rò rỉ: dưới 1 giờ.
- Tổng dưới 8 giờ, **không cần cắt lưới**.

## Bước 1: E1 trên Sparkov

Tái tạo:
```
$env:PYTHONIOENCODING = "utf-8"
python src/run_e1.py --config configs/e1_sparkov.yaml --smoke --jobs 12
python src/run_e1.py --config configs/e1_sparkov.yaml --jobs 12
python src/run_e1.py --config configs/e1_sparkov_card.yaml --smoke --jobs 10
python src/run_e1.py --config configs/e1_sparkov_card.yaml --jobs 10
python src/run_e1.py --config configs/e1_sparkov_ep100.yaml --smoke --jobs 6
python src/run_e1.py --config configs/e1_sparkov_ep100.yaml --jobs 12
python src/run_e1.py --config configs/e1_sparkov_local_ep100.yaml --smoke --jobs 6
python src/run_e1.py --config configs/e1_sparkov_local_ep100.yaml --jobs 12
python src/run_e1.py --config configs/e1_sparkov_local_ep300.yaml --jobs 12
python scripts/local_best.py --jobs 15
python scripts/mlp_epochs.py --jobs 12
cd src; python report_e1_sparkov.py; python report_fl_vs_local.py
```
Thời gian thật: khoảng 9 phút cho E1 (90 job) và 1,5 phút cho kiểm tra rò rỉ (12 tiến trình).

Giao thức giống ULB: test toàn cục cố định (ngẫu nhiên phân tầng, split_seed 2026), seed 0–4, α ∈ {100; 1; 0,1}, min20 là bản chính, pure để phụ lục, FedAvg 100 vòng và báo cáo **ở vòng cuối**, `preprocessing: fixed`. MLP tập trung bản chính là bản **dừng sớm** (patience 5, cùng siêu tham số với MLP local). Khác ULB ở hai điểm: `min_legit` = 5 000 (bước 0) và **trần epoch của MLP tập trung (dừng sớm) là 100 thay vì 30** (mục "Trần epoch của MLP" bên dưới; bản trần 30 ở phụ lục). MLP tập trung bản chính: `results/e1_sparkov_ep100_*.csv`. **MLP local bản chính (từ 23/12/2026), như ULB: 100 epoch cố định, lấy epoch cuối, không dừng sớm** (`results/e1_sparkov_local_ep100_*.csv`); độ nhạy 300 epoch (`e1_sparkov_local_ep300_*.csv`); bản dừng sớm trần 100 (`e1_sparkov_ep100_*.csv`, mốc chính cũ) ở phụ lục. Kết quả: `results/e1_sparkov_runs.csv`, `_per_bank.csv`, `_history.csv` (schema E1); bảng: `results/e1_sparkov_summary.csv`.

### AUPRC trên test toàn cục, min20 (mean ± std qua 5 seed)

| | Sparkov α = 100 | α = 1 | α = 0,1 | ULB α = 100 | α = 1 | α = 0,1 |
|---|---|---|---|---|---|---|
| XGBoost tập trung | 0,895 ± 0,005 | 0,892 ± 0,002 | 0,893 ± 0,006 | | | |
| MLP tập trung (dừng sớm, trần 100) | 0,821 ± 0,010 | 0,824 ± 0,011 | 0,823 ± 0,025 | | | |
| LR tập trung | 0,389 ± 0,007 | 0,388 ± 0,011 | 0,392 ± 0,005 | | | |
| FedAvg (MLP, vòng 100) | 0,644 ± 0,026 | 0,556 ± 0,088 | 0,275 ± 0,180 | 0,806 ± 0,016 | 0,782 ± 0,020 | 0,741 ± 0,034 |
| MLP local 100 epoch (chính) | 0,556 ± 0,031 | 0,453 ± 0,054 | 0,282 ± 0,084 | 0,744 ± 0,006 | 0,716 ± 0,020 | 0,685 ± 0,029 |
| XGBoost local | 0,771 ± 0,007 | 0,712 ± 0,012 | 0,559 ± 0,076 | 0,779 ± 0,019 | 0,754 ± 0,035 | 0,667 ± 0,086 |
| Local chọn theo validation (MLP 100 epoch hoặc XGBoost) | 0,771 (= XGBoost, 75/75 ô) | 0,712 | 0,559 | 0,775 ± 0,017 | 0,743 ± 0,030 | 0,715 ± 0,048 |
| LR local | 0,379 ± 0,006 | 0,342 ± 0,025 | 0,238 ± 0,043 | | | |
| *Phụ lục: MLP tập trung, trần 30* | 0,790 ± 0,018 | 0,786 ± 0,032 | 0,790 ± 0,019 | | | |
| *Phụ lục: MLP local 300 epoch* | 0,581 | 0,493 | 0,323 | 0,729 | 0,705 | 0,653 |
| *Phụ lục: MLP local dừng sớm (Sparkov trần 100, ULB trần 30)* | 0,505 ± 0,043 | 0,406 ± 0,050 | 0,225 ± 0,080 | 0,701 ± 0,022 | 0,674 ± 0,066 | 0,547 ± 0,088 |
| *Phụ lục: MLP local dừng sớm, trần 30* | 0,404 ± 0,016 | 0,288 ± 0,042 | 0,124 ± 0,048 | | | |

ULB: MLP tập trung dừng sớm với trần 30 (gần như không chạm trần ở ULB). Local chọn theo validation kém XGBoost local ở ULB α = 100 và 1; trên Sparkov nó luôn chọn XGBoost (`results/local_best_summary.csv`).

Tập trung gộp 3 α (15 lần chạy, `results/e1_sparkov_central_pooled.csv`), min20: Sparkov XGBoost 0,893 ± 0,005, MLP 0,823 ± 0,016 (trần 100; trần 30: 0,789 ± 0,022), LR 0,390 ± 0,007; ULB XGBoost 0,847 ± 0,006, MLP 0,795 ± 0,028, LR 0,757 ± 0,009. Bảng pure (phụ lục) nằm trong `results/e1_sparkov_summary.csv`; số gần như trùng min20 ở α = 100 và 1, còn ở α = 0,1 thì FedAvg pure kém hơn (0,192 ± 0,248).

### FedAvg so với MLP local

Cùng định nghĩa với E2/E3: hiệu cặp theo seed (FedAvg − trung bình MLP local 5 ngân hàng), CI t 95 % (4 bậc tự do); `gain_global` theo từng (ngân hàng, seed) = AUPRC FedAvg − AUPRC MLP local của chính ngân hàng đó, cả hai trên test toàn cục (`results/e1_fedavg_vs_local_both.csv`; mốc MLP local 100 epoch ở cả hai dataset). Kiểm tra: cách tính này cho lại đúng số ULB của E2/E3 (+0,066 và 21/25 ở α = 1; +0,056 và 20/25 ở α = 0,1).

| Dataset | α | Hiệu | CI 95 % | Seed thắng | `gain_global` > 0 | `gain_global` nhỏ nhất / trung vị |
|---|---|---|---|---|---|---|
| Sparkov | 100 | +0,088 | [+0,072; +0,105] | 5/5 | 25/25 | +0,023 / +0,090 |
| Sparkov | 1 | +0,103 | [+0,040; +0,167] | 5/5 | 18/25 | −0,105 / +0,054 |
| Sparkov | 0,1 | −0,007 | [−0,150; +0,137] | 3/5 | 16/25 | −0,449 / +0,014 |
| ULB | 100 | +0,062 | [+0,039; +0,085] | 5/5 | 25/25 | +0,004 / +0,056 |
| ULB | 1 | +0,066 | [+0,034; +0,098] | 5/5 | 21/25 | −0,032 / +0,045 |
| ULB | 0,1 | +0,056 | [−0,011; +0,122] | 4/5 | 20/25 | −0,052 / +0,033 |

Mốc MLP local dừng sớm (phụ lục) cho hiệu lớn hơn: Sparkov trần 100 +0,139 / +0,150 / +0,050 (25 / 20 / 16 cặp), trần 30 +0,240 / +0,269 / +0,151 (25 / 24 / 19 cặp) ở α = 100 / 1 / 0,1 (`results/e1_sparkov_mlp_cap.csv`, `results/dataset2_fl_vs_local.csv`); ULB +0,105 / +0,109 / +0,194. So với XGBoost local (Sparkov), FedAvg 100 vòng kém có ý nghĩa ở cả ba α: −0,127 / −0,156 / −0,284, p Holm 0,002 / 0,026 / 0,026 (`results/dataset2_fl_vs_local.csv`).

- **FedAvg hơn MLP local cùng kiến trúc ở cả hai dataset ở α = 100 và 1** (Sparkov +0,088 và +0,103, CI > 0; 25/25 và 18/25 cặp có `gain_global` > 0). Ở α = 0,1 của Sparkov, trung bình −0,007 với 16/25 cặp được lợi, CI chứa 0, vì FedAvg ở α = 0,1 rất bất ổn theo seed (std 0,18). Theo quy ước: ở α = 0,1, "không phát hiện được lợi ích có ý nghĩa thống kê" với 5 seed, ở cả hai dataset (ULB +0,056 [−0,011; +0,122]; với mốc cũ dừng sớm, ULB α = 0,1 từng có ý nghĩa: +0,19). Với XGBoost local, FedAvg 100 vòng không hơn ở dataset nào (ULB: CI chứa 0; Sparkov: kém có ý nghĩa).
- **Lưu ý quan trọng: trên Sparkov, MLP (cả FedAvg lẫn local) học chậm hơn hẳn ULB.**
  - FedAvg **chưa hội tụ ở vòng 100** (AUPRC trung bình theo vòng, `results/e1_sparkov_history.csv`): ở α = 100, min20 là 0,528 (vòng 50), 0,590 (75), 0,623 (90), 0,644 (100), tức vẫn tăng khoảng 0,02 mỗi 10 vòng; α = 1 cũng vậy (0,480 → 0,556 từ vòng 50 đến 100). Trên ULB, FedAvg đã đi ngang từ vòng 25–50.
  - MLP local 100 epoch chỉ đạt 0,56 ở α = 100 (dừng sớm trần 100: 0,51; trần 30: 0,40; 300 epoch: 0,58), trong khi XGBoost local đạt 0,77 trên cùng dữ liệu.
  - Hệ quả: số FedAvg của E1 trên Sparkov đo **trong ngân sách 100 vòng của giao thức ULB**, chưa phải mức tiệm cận. Số vòng của FedAvg E1 KHÔNG đổi (chốt từ ULB); mốc off 300 vòng ở bước 2 cho biết FedAvg đạt bao nhiêu với 300 vòng (mục chẩn đoán α = 100).
- LR trên Sparkov rất yếu (0,39 so với 0,76 ở ULB), hợp lý vì tín hiệu nằm ở tương tác phi tuyến (giờ × số tiền × loại giao dịch); đặc trưng ULB là thành phần PCA nên gần tuyến tính hơn. XGBoost mạnh hơn MLP tập trung khoảng 0,10 ở cả hai dataset.

### Trần epoch của MLP: 30 → 100 (điều chỉnh do chưa hội tụ)

*Từ 23/12/2026 mốc MLP local chính là bản 100 epoch cố định (không dừng sớm) ở cả hai dataset; mục này giữ lại vì nó giải thích trần 100 của MLP tập trung và của mốc local cũ (nay ở phụ lục).*

MLP tập trung và MLP local dừng sớm theo AUPRC val (patience 5) với trần 30 epoch. Trần này đặt cho ULB, và ở ULB gần như không chạm tới; trên Sparkov nó bị chạm ở phần lớn lần chạy, tức baseline **chưa hội tụ** (`scripts/mlp_epochs.py` train lại đúng từng lần chạy, kiểm tra run_id và AUPRC trùng số đã ghi, rồi ghi số epoch thực tế: `results/mlp_epochs.csv`, `results/mlp_epochs_summary.csv`). Vì vậy chạy lại MLP tập trung và MLP local của Sparkov (min20 và pure) với **trần 100, giữ nguyên quy tắc dừng sớm và patience** (`configs/e1_sparkov_ep100.yaml`). Đây là điều chỉnh do chưa hội tụ, cùng loại với E3 v2 (chẩn đoán trên quá trình train, không phải trên test). `epochs` là tham số baseline nằm trong mã băm run_id của baseline, nên không cần khoá mới; ULB đọc `e1.yaml` không đổi nên run_id của ULB giữ nguyên. Từ đây MLP tập trung của Sparkov là bản trần 100; bản trần 30 ở phụ lục. MLP local dừng sớm trần 100 là mốc chính đến 23/12/2026, nay ở phụ lục.

Số lần chạy chạm trần (min20; epoch tốt nhất: trung bình):

| | ULB, trần 30 | Sparkov, trần 30 | Sparkov, trần 100 |
|---|---|---|---|
| MLP tập trung, 15 lần | 0/15 (dừng ở epoch 11–29; tốt nhất 15) | **15/15** (tốt nhất 29,4) | 0/15 (dừng ở epoch 37–64; tốt nhất 45) |
| MLP local α = 100, 25 lần | 0/25 | **24/25** | 0/25 |
| MLP local α = 1, 25 lần | 1/25 | **20/25** | 4/25 |
| MLP local α = 0,1, 25 lần | 6/25 | 12/25 | 4/25 |

Trước/sau (Sparkov, min20; `results/e1_sparkov_mlp_cap.csv`, có cả pure):

| α | Trần | MLP tập trung | MLP local (dừng sớm) | FedAvg (vòng 100) | FedAvg − local | CI 95 % | `gain_global` > 0 |
|---|---|---|---|---|---|---|---|
| 100 | 30 | 0,790 | 0,404 | 0,644 | +0,240 | [+0,195; +0,286] | 25/25 |
| 100 | **100** | **0,821** | **0,505** | 0,644 | **+0,139** | [+0,108; +0,169] | **25/25** |
| 1 | 30 | 0,786 | 0,288 | 0,556 | +0,269 | [+0,201; +0,337] | 24/25 |
| 1 | **100** | **0,824** | **0,406** | 0,556 | **+0,150** | [+0,054; +0,246] | **20/25** |
| 0,1 | 30 | 0,790 | 0,124 | 0,275 | +0,151 | [−0,030; +0,332] | 19/25 |
| 0,1 | **100** | **0,823** | **0,225** | 0,275 | **+0,050** | [−0,126; +0,226] | **16/25** |

Nới trần tăng MLP local khoảng +0,10 và MLP tập trung khoảng +0,03, nên hiệu FedAvg − local giảm khoảng một nửa; kết luận định tính ở α = 100 và 1 (CI > 0) không đổi, ở α = 0,1 vẫn chưa có ý nghĩa thống kê.

### Kiểm tra rò rỉ theo thẻ

Cùng cấu hình (α = 1, min20, seed 0–4), chỉ đổi test toàn cục sang bản tách theo thẻ (`configs/e1_sparkov_card.yaml`, `global_test: card`; 197 thẻ, 62 193 dòng, 320 ca gian lận, không thẻ nào xuất hiện ở phía train). Lưu ý: đổi test thì phần train và phép chia ngân hàng cũng đổi theo, nên hiệu gồm cả nhiễu do phép chia. Kết quả: `results/e1_sparkov_card_*.csv`, `results/e1_sparkov_leak_check.csv`.

| Mô hình | AUPRC, test ngẫu nhiên | AUPRC, test theo thẻ | Hiệu (thẻ − ngẫu nhiên), cặp theo seed | CI 95 % | Seed thẻ thấp hơn |
|---|---|---|---|---|---|
| XGBoost tập trung | 0,892 ± 0,002 | 0,887 ± 0,002 | −0,004 | [−0,008; −0,001] | 5/5 |
| FedAvg (vòng 100) | 0,556 ± 0,088 | 0,493 ± 0,123 | −0,064 | [−0,285; +0,158] | 4/5 |

ROC-AUC: XGBoost +0,001 (0,9965 → 0,9972), FedAvg −0,004.

- **XGBoost:** có rò rỉ theo thẻ, nhưng rất nhỏ (−0,004 AUPRC, nhất quán ở 5/5 seed). Đặc trưng theo chủ thẻ (tuổi, giới tính, dân số thành phố) gần như định danh được chủ thẻ, nhưng mô hình mạnh nhất không hưởng lợi đáng kể từ đó.
- **FedAvg:** trung bình thấp hơn 0,064, nhưng CI rất rộng và chứa 0, vì FedAvg ở vòng 100 chưa hội tụ và dao động mạnh theo seed (std 0,09–0,12). Không phát hiện được rò rỉ có ý nghĩa thống kê, cũng không loại trừ được.
- Kết luận cho bước 2–3: dùng test ngẫu nhiên như ULB là chấp nhận được. Kết quả Sparkov có thể lạc quan hơn một chút so với kịch bản gặp thẻ mới; mức này nhỏ với XGBoost và chưa đo được chính xác với FedAvg.

## Bước 2: E3 trên Sparkov (rút gọn)

Tái tạo (MLP local 100 epoch và 300 epoch, XGBoost local và local chọn theo validation phải có trước, xem bước 1):
```
$env:PYTHONIOENCODING = "utf-8"
python src/run_e3.py --config configs/e3_sparkov.yaml --smoke --parts off main --jobs 6
python src/run_e3.py --config configs/e3_sparkov.yaml --parts off --jobs 12
python src/run_e3.py --config configs/e3_sparkov.yaml --parts main --jobs 6
cd src; python report_e3.py --config ../configs/e3_sparkov.yaml; python report_e3.py; python report_dataset2.py; python report_fl_vs_local.py
```
`--jobs 6` cho phần main: với 12 tiến trình DP, máy 31 GB hết RAM (15/60 lần chạy lỗi `MemoryError` ở lần đầu, chạy lại đúng các lần đó với 6 tiến trình; `pending()` bỏ qua lần chạy đã xong). Thời gian thật: phần off khoảng 5 phút, phần main khoảng 2,5 giờ (DP 3,5–6,8 s/vòng khi chạy song song).

**Cấu hình: dùng nguyên cấu hình E3 v2 đã chọn trên ULB, KHÔNG tinh chỉnh lại** (`configs/e3_sparkov.yaml`, `chosen` viết cứng): 300 vòng, C = 3, lr = 1e-3, batch 512, δ = 1e-6, Poisson sampling, DP mức mẫu, ε của mỗi ngân hàng. Đây là kiểm tra tính khái quát **của cấu hình**, không phải ước lượng chi phí DP tốt nhất có thể đạt trên Sparkov. Lưới: {off 300 vòng, clip_only, ε = 8, 4, 2, 1} × α ∈ {1; 0,1} × min20 × seed 0–4; bỏ ε = 0,5 (trên ULB đã sụp gần hết). Mode off 100 vòng (FedAvg E1) chạy lại để có checkpoint, trùng E1 Sparkov tới 0 (10 lần chạy). Thêm off 300 vòng ở α = 100 chỉ để chẩn đoán. Mốc MLP local: 100 epoch cố định (`e1_sparkov_local_ep100_runs.csv`); đối chiếu: XGBoost local (= local chọn theo validation trên Sparkov), MLP local 300 epoch, MLP local dừng sớm trần 100 (phụ lục; `results/e3_sparkov_vs_local_*.csv`). Kết quả: `results/e3_sparkov_*.csv` (schema E3), `results/dataset2_*.csv`; checkpoint ở `checkpoints/e3_sparkov/` (không commit).

### ε – AUPRC, hai dataset (min20, mean ± std qua 5 seed; `results/dataset2_eps_auprc.csv`)

![ε – AUPRC](../figures/dataset2_eps_auprc.png)

| Mode | ULB α = 1 | Sparkov α = 1 | ULB α = 0,1 | Sparkov α = 0,1 |
|---|---|---|---|---|
| off 300 vòng | 0,766 ± 0,013 | 0,654 ± 0,123 | 0,742 ± 0,036 | 0,324 ± 0,229 |
| clip_only | 0,757 ± 0,022 | 0,665 ± 0,087 | 0,722 ± 0,043 | 0,307 ± 0,185 |
| ε = 8 | 0,719 ± 0,012 | 0,260 ± 0,066 | 0,594 ± 0,188 | 0,089 ± 0,099 (2 sụp) |
| ε = 4 | 0,701 ± 0,014 | 0,116 ± 0,048 | 0,515 ± 0,266 | 0,034 ± 0,034 (2 sụp) |
| ε = 2 | 0,683 ± 0,012 | 0,033 ± 0,011 | 0,217 ± 0,305 (1 sụp) | 0,015 ± 0,011 (2 sụp) |
| ε = 1 | 0,535 ± 0,130 | 0,017 ± 0,005 | 0,118 ± 0,262 (4 sụp) | 0,011 ± 0,007 (2 sụp) |
| MLP local 100 epoch (mốc) | 0,716 | 0,453 | 0,685 | 0,282 |
| XGBoost local | 0,754 | 0,712 | 0,667 | 0,559 |
| off 100 vòng (E1, phụ lục) | 0,782 | 0,556 | 0,741 | 0,275 |

Sụp = AUPRC ≤ 2 × tỉ lệ gian lận của test toàn cục (Sparkov 0,0104), không loại khỏi trung bình. Trên Sparkov có 8/60 lần sụp, đều ở α = 0,1 seed 0 và 3, ở mọi ε; đó cũng là hai seed mà FedAvg không DP đã yếu (0,078 và 0,130). ε thực tế lớn nhất khớp đích (ε = 8: 7,99999). **Kết quả DP trên Sparkov phản ánh việc dùng nguyên cấu hình tinh chỉnh trên ULB, không tinh chỉnh lại**: ε = 8 chỉ đạt 0,26 ở α = 1 (ULB 0,72).

### FL so với MLP local, số cặp (ngân hàng, seed) có `gain_global` > 0

Cách đếm như E2/E3: `gain_global` = AUPRC (test toàn cục) của mô hình FL − AUPRC (test toàn cục) của MLP local 100 epoch của chính ngân hàng đó, 25 cặp mỗi ô; hiệu theo seed (FL − trung bình 5 ngân hàng) với CI t 95 % (4 bậc tự do). Không tính CI trên 25 cặp (không độc lập). `results/dataset2_gain_counts.csv`, `results/e3_sparkov_vs_local.csv`, `results/e3_v2_vs_local.csv`.

| Mode | ULB α = 1 | Sparkov α = 1 | ULB α = 0,1 | Sparkov α = 0,1 |
|---|---|---|---|---|
| off 300 vòng | 20/25; +0,049 [+0,029; +0,069] | 23/25; +0,201 [+0,096; +0,307] | 20/25; +0,056 [−0,011; +0,123] | 16/25; +0,043 [−0,159; +0,245] |
| clip_only | 18/25; +0,040 [+0,031; +0,049] | 24/25; +0,212 [+0,144; +0,279] | 14/25; +0,037 [−0,040; +0,113] | 14/25; +0,026 [−0,141; +0,192] |
| ε = 8 | 12/25; +0,002 [−0,016; +0,020] | 5/25; −0,193 [−0,274; −0,112] | 7/25; −0,091 [−0,344; +0,161] | 5/25; −0,192 [−0,269; −0,116] |
| ε = 4 | 10/25; −0,015 [−0,032; +0,002] | 1/25; −0,337 [−0,415; −0,259] | 5/25; −0,170 [−0,519; +0,178] | 2/25; −0,248 [−0,322; −0,174] |
| ε = 2 | 6/25; −0,034 [−0,056; −0,012] | 0/25; −0,420 [−0,488; −0,352] | 3/25; −0,468 [−0,867; −0,069] | 0/25; −0,266 [−0,358; −0,174] |
| ε = 1 | 1/25; −0,181 [−0,327; −0,035] | 0/25; −0,436 [−0,504; −0,368] | 1/25; −0,567 [−0,922; −0,212] | 0/25; −0,271 [−0,367; −0,174] |

Với mốc cũ (MLP local dừng sớm, phụ lục: `results/e3_sparkov_vs_local_earlystop.csv`, `results/e3_v2_vs_local_earlystop.csv`) các hiệu lớn hơn, nhưng ở Sparkov ε hữu hạn vẫn âm với CI dưới 0 ở mọi ô.

Sparkov, mốc FL chính khi so FL với local (không DP) là **FedAvg off 300 vòng**, vì FedAvg 100 vòng chưa hội tụ; FedAvg 100 vòng (E1) để phụ lục. Mỗi ô: hiệu theo seed [CI 95 %], số cặp có `gain_global` > 0; cột XGBoost có thêm p gốc / p Holm (Holm qua 3 mức α). Trên Sparkov, local chọn theo validation chọn XGBoost ở 75/75 ô nên trùng cột XGBoost (`results/dataset2_fl_vs_local.csv`, `results/fl_vs_local.csv`):

| Mốc FL | α | FedAvg | − MLP local 100 epoch | − XGBoost local (= local chọn theo validation) | − MLP local 300 epoch |
|---|---|---|---|---|---|
| off 300 vòng (chính) | 100 | 0,786 | +0,230 [+0,197; +0,263]; 25/25 | +0,015 [−0,016; +0,045]; 17/25; p 0,26 / 0,52 | +0,205 [+0,182; +0,228]; 25/25 |
| off 300 vòng (chính) | 1 | 0,654 | +0,201 [+0,096; +0,307]; 23/25 | −0,058 [−0,219; +0,103]; 7/25; p 0,37 / 0,52 | +0,161 [+0,035; +0,287]; 21/25 |
| off 300 vòng (chính) | 0,1 | 0,324 | +0,043 [−0,159; +0,245]; 16/25 | −0,235 [−0,467; −0,003]; 4/25; p 0,049 / 0,145 | +0,001 [−0,207; +0,210]; 16/25 |
| E1 100 vòng (phụ lục) | 100 | 0,644 | +0,088 [+0,072; +0,105]; 25/25 | −0,127 [−0,162; −0,092]; 0/25; p 0,0005 / 0,002 | +0,064 [+0,040; +0,087]; 24/25 |
| E1 100 vòng (phụ lục) | 1 | 0,556 | +0,103 [+0,040; +0,167]; 18/25 | −0,156 [−0,273; −0,038]; 2/25; p 0,021 / 0,026 | +0,064 [−0,020; +0,147]; 11/25 |
| E1 100 vòng (phụ lục) | 0,1 | 0,275 | −0,007 [−0,150; +0,137]; 16/25 | −0,284 [−0,468; −0,100]; 2/25; p 0,013 / 0,026 | −0,048 [−0,204; +0,108]; 13/25 |

- **FedAvg 300 vòng chưa hơn XGBoost local ở mức α nào.** Ở α = 100, +0,015 với CI chứa 0 (17/25 cặp). Ở α = 1, −0,058, CI chứa 0. Ở α = 0,1, −0,235 [−0,467; −0,003]: p gốc 0,049 nhưng p Holm 0,145, nên chưa viết là "thua có ý nghĩa"; chỉ viết được rằng FedAvg không hơn XGBoost local. FedAvg 100 vòng (chưa hội tụ) thì kém XGBoost local có ý nghĩa ở cả ba α.
- So với MLP local cùng kiến trúc, kết luận giống nhau với mốc 100 epoch và 300 epoch: hơn ở α = 100 và 1 (CI > 0), chưa có ý nghĩa ở α = 0,1.

### Chi phí cắt và chi phí nhiễu (hiệu cặp theo seed, CI t 95 %; `results/dataset2_clip_noise.csv`)

Chi phí cắt = off 300 vòng − clip_only; chi phí nhiễu = clip_only − ε (cùng 300 vòng, C, lr).

| | ULB α = 1 | Sparkov α = 1 | ULB α = 0,1 | Sparkov α = 0,1 |
|---|---|---|---|---|
| Cắt | +0,009 [−0,015; +0,033] | −0,011 [−0,064; +0,042] | +0,019 [+0,002; +0,037] | +0,017 [−0,090; +0,124] |
| Nhiễu, ε = 8 | +0,038 [+0,017; +0,058] | +0,405 [+0,349; +0,461] | +0,128 [−0,104; +0,359] | +0,218 [+0,069; +0,366] |
| Nhiễu, ε = 4 | +0,055 [+0,038; +0,073] | +0,549 [+0,475; +0,623] | +0,207 [−0,118; +0,533] | +0,274 [+0,085; +0,462] |
| Nhiễu, ε = 2 | +0,074 [+0,054; +0,094] | +0,632 [+0,531; +0,732] | +0,505 [+0,145; +0,865] | +0,292 [+0,075; +0,508] |
| Nhiễu, ε = 1 | +0,221 [+0,079; +0,363] | +0,648 [+0,542; +0,754] | +0,604 [+0,298; +0,910] | +0,296 [+0,075; +0,518] |

### Cơ chế: DP-SGD cắt gần như toàn bộ gradient của lớp gian lận

Tỉ lệ gradient từng mẫu có chuẩn > C = 3, gộp 5 ngân hàng trong một lần chạy, mean qua 5 seed (`results/dataset2_clip_frac.csv`; mẫu hợp lệ bị cắt ≤ 0,2 % ở mọi ô, nên chỉ ghi khi khác 0 đáng kể).

| Dataset, α | Mode | Gian lận, vòng 1 | vòng 100 | vòng 300 | Hợp lệ, vòng 1 / 100 / 300 |
|---|---|---|---|---|---|
| ULB, 1 | clip_only | 0,82 | 0,26 | 0,18 | 0,0004 / 0,0001 / 0,0000 |
| ULB, 1 | ε = 8 | 0,73 | 0,65 | 0,41 | 0,0007 / 0,0002 / 0,0002 |
| ULB, 1 | ε = 4 | 0,71 | 1,00 | 0,52 | 0,0008 / 0,0001 / 0,0002 |
| ULB, 1 | ε = 2 | 0,67 | 1,00 | 0,79 | 0,0011 / 0,0000 / 0,0002 |
| ULB, 1 | ε = 1 | 0,62 | 1,00 | 1,00 | 0,0015 / 0,0000 / 0,0001 |
| ULB, 0,1 | clip_only | 0,65 | 0,37 | 0,32 | ≤ 0,0003 |
| ULB, 0,1 | ε = 8 | 0,60 | 0,89 | 0,87 | ≤ 0,0005 |
| ULB, 0,1 | ε = 1 | 0,54 | 1,00 | 1,00 | ≤ 0,0012 |
| Sparkov, 1 | clip_only | 0,21 | 0,70 | 0,53 | 0,0000 / 0,0005 / 0,0006 |
| Sparkov, 1 | ε = 8 / 4 / 2 / 1 | 0,12 / 0,08 / 0,04 / 0,01 | 1,00 | 1,00 | 0,0000 |
| Sparkov, 0,1 | clip_only | 0,10 | 0,86 | 0,81 | ≤ 0,0002 |
| Sparkov, 0,1 | ε = 8 / 4 / 2 / 1 | 0,05 / 0,04 / 0,04 / 0,03 | 1,00 | 1,00 | 0,0000 |

- **Trên Sparkov, khi có nhiễu, gradient của 100 % mẫu gian lận bị cắt từ vòng 100 (đến vòng 300), ở mọi ε và cả hai α.** Trên ULB, ở ε = 8 tỉ lệ này là 41–65 % (α = 1, vòng 300 và 100), và lên 100 % ở ε ≤ 4 (vòng 100) hoặc ε = 1 (vòng 300).
- Mẫu hợp lệ gần như không bao giờ bị cắt (≤ 0,2 %).
- Mô tả: khi bị cắt, mỗi ca gian lận chỉ đóng góp vào tổng gradient tối đa bằng một giao dịch hợp lệ (chuẩn ≤ C), trong khi gian lận chỉ chiếm khoảng 0,2 % (ULB) đến 0,5 % (Sparkov) dữ liệu. Nhiễu Gauss thêm vào có độ lớn tỉ lệ với C, không phụ thuộc vào lớp.
- Ở vòng 1, Sparkov có tỉ lệ cắt mẫu gian lận thấp hơn ULB nhiều (0,21 so với 0,82 ở clip_only). Với clip_only, tỉ lệ này **tăng** dần trên Sparkov (0,21 → 0,70 → 0,53) nhưng **giảm** dần trên ULB (0,82 → 0,26 → 0,18).

### clip_only so với off 300 vòng (chẩn đoán)

Theo từng seed (AUPRC test toàn cục, `results/dataset2_clip_vs_off.csv`):

| Dataset, α | Seed 0 | 1 | 2 | 3 | 4 | clip − off (CI 95 %) | clip cao hơn |
|---|---|---|---|---|---|---|---|
| Sparkov, 1 | −0,024 | +0,081 | +0,016 | +0,001 | −0,021 | +0,011 [−0,042; +0,064] | 3/5 |
| Sparkov, 0,1 | +0,051 | −0,036 | −0,154 | +0,060 | −0,007 | −0,017 [−0,124; +0,090] | 2/5 |
| ULB, 1 | +0,009 | +0,000 | −0,025 | −0,034 | +0,004 | −0,009 [−0,033; +0,015] | 3/5 |
| ULB, 0,1 | −0,011 | −0,026 | −0,017 | −0,003 | −0,040 | −0,019 [−0,037; −0,002] | 0/5 |

AUPRC theo vòng, α = 1 (đường mảnh: từng seed; đường đậm: trung bình):

![clip_only và off theo vòng](../figures/dataset2_clip_vs_off_by_round.png)

- Trên Sparkov, giữa clip_only và off 300 vòng **không phát hiện được khác biệt có ý nghĩa thống kê** ở cả hai α. Đường trung bình của off nằm trên clip_only gần suốt quá trình train; hai đường chỉ gặp nhau quanh vòng 250–300.
- Cách giải thích chính (H2): **biến động giữa các seed.** Mức clip_only cao hơn ở α = 1 phần lớn đến từ seed 1, nơi off 300 vòng bị kẹt quanh 0,42–0,45 từ vòng 50 tới vòng 300, còn clip_only cùng seed lên được 0,53. Trên ULB cũng có 3/5 seed clip_only cao hơn ở α = 1.
- H1 (**giả thuyết chưa kiểm chứng**): trên Sparkov một phần lớn ca gian lận vẫn bị dự đoán sai với loss lớn suốt quá trình train (tỉ lệ cắt tăng 0,21 → 0,70, ngược ULB), nên cắt gradient tác động như một loss bền vững làm giảm ảnh hưởng của các ca khó; điều này có thể giúp một seed bị kẹt và hại seed khác (α = 0,1, seed 2: −0,154).

### Chẩn đoán FedAvg so với MLP tập trung ở α = 100

Ở α = 100 (gần IID), FedAvg 100 vòng (0,644) thấp hơn hẳn MLP tập trung, còn trên ULB hai số này xấp xỉ nhau. Off 300 vòng, α = 100, min20 (`results/e3_sparkov_alpha100_diag.csv`):

| Seed | Vòng 100 | Vòng 200 | Vòng 300 | MLP tập trung (trần 100) | Vòng 300 − tập trung |
|---|---|---|---|---|---|
| 0 | 0,638 | 0,754 | 0,784 | 0,823 | −0,039 |
| 1 | 0,656 | 0,741 | 0,758 | 0,828 | −0,069 |
| 2 | 0,624 | 0,761 | 0,796 | 0,827 | −0,031 |
| 3 | 0,620 | 0,751 | 0,779 | 0,803 | −0,024 |
| 4 | 0,683 | 0,795 | 0,812 | 0,822 | −0,010 |
| **Trung bình** | **0,644** | **0,761** | **0,786** | **0,821** | **−0,035** |

- Với 300 vòng, FedAvg thấp hơn MLP tập trung 0,035 (< 0,05), so với 0,177 ở vòng 100: phần lớn khoảng cách ở E1 là do FedAvg chưa hội tụ trong 100 vòng. So với MLP tập trung trần 30 (0,790), khoảng cách chỉ còn 0,004.
- Trạng thái optimizer Adam của client **được khởi tạo lại mỗi vòng** (`fed.local_train` và `fed.local_train_dp` tạo optimizer mới ở mỗi lần gọi, tức mỗi vòng). Cách làm này **giống nhau ở cả hai dataset** (cùng hàm), nên không giải thích được khác biệt giữa ULB và Sparkov.
- MLP tập trung: trên ULB dừng sớm ở epoch 11–29 (trung bình 20); trên Sparkov không dừng sớm lần nào trong trần 30 và dừng ở epoch 37–64 khi trần là 100 (`results/mlp_epochs_summary.csv`). Sparkov cần nhiều bước học hơn hẳn ULB, với cả MLP tập trung lẫn FedAvg.

### Hội tụ

Hiệu AUPRC trung bình giữa vòng 250 và 300 (trượt 10 vòng; `results/e3_sparkov_plateau.csv`, cùng tiêu chí với E3 ULB: "đi ngang" nếu < 0,01): off 300 vòng đi ngang ở cả ba α (+0,009 ở α = 100, +0,001 ở α = 1, −0,003 ở α = 0,1); clip_only +0,008 (α = 1) và +0,015 (α = 0,1); ε = 8 và 4 **còn tăng** (+0,06 và +0,04 ở α = 1; +0,03 và +0,01 ở α = 0,1); ε ≤ 2 đi ngang nhưng ở mức gần sụp. Đi ngang theo tiêu chí này không có nghĩa là đã tới mức tiệm cận: FedAvg 300 vòng vẫn thấp hơn MLP tập trung 0,035 ở α = 100, và ở α = 1 seed 1 bị kẹt ở mức thấp. Chi phí DP ở mọi ε của Sparkov là đo **trong ngân sách 300 vòng**.

## Bước 3: các kết luận chính của ULB có lặp lại trên Sparkov không?

**(a) FedAvg hơn MLP local cùng kiến trúc: lặp lại ở α = 100 và 1, chưa phát hiện được ở α = 0,1 (giống ULB với mốc mới).** Mốc chính (off 300 vòng so với MLP local 100 epoch): +0,230 (25/25 cặp có `gain_global` > 0) ở α = 100 và +0,201 (23/25) ở α = 1, CI 95 % > 0. Ở α = 0,1: +0,043 với 16/25 cặp, CI chứa 0, nên không phát hiện được lợi ích có ý nghĩa thống kê (ULB α = 0,1 cũng vậy: +0,056 [−0,011; +0,122], 20/25). Kết luận này giữ nguyên với MLP local 300 epoch, với FedAvg 100 vòng và với các mốc dừng sớm (phụ lục). **So với XGBoost local thì chưa chứng minh được lợi thế ở mức α nào, ở cả hai dataset** (Sparkov: +0,015 / −0,058 / −0,235, p Holm 0,52 / 0,52 / 0,145; ULB, FedAvg 100 vòng: +0,027 / +0,029 / +0,074, p Holm 0,20 / 0,24 / 0,13).

**(b) Với ε hữu hạn, FL + DP không hơn MLP local: hướng kết luận lặp lại; mức độ không so sánh được giữa hai dataset** vì cấu hình DP được tinh chỉnh trên ULB và không tinh chỉnh lại cho Sparkov. Trên Sparkov chỉ 0–5/25 cặp có `gain_global` > 0 ở ε = 8 → 1 (cả hai α), và hiệu trung bình âm với CI dưới 0 ở mọi ε của cả hai α. ULB (mốc MLP local 100 epoch): ≤ 12/25 cặp; ε = 8 ở α = 1 hoà (+0,002), ε ≤ 2 kém có ý nghĩa ở cả hai α, các ô còn lại CI chứa 0. Giả thuyết H3 (**chưa kiểm chứng**): Sparkov cần nhiều bước học hơn hẳn (không DP cần khoảng 250 vòng, ULB khoảng 25), nên với cùng ngân sách ε, nhiễu tích luỹ lấn át tín hiệu của lớp gian lận (bị cắt toàn bộ từ vòng 100) trước khi mô hình kịp học.

**(c) Chi phí chủ yếu đến từ nhiễu, không phải từ cắt gradient: lặp lại.** Cắt: −0,011 [−0,064; +0,042] (α = 1) và +0,017 [−0,090; +0,124] (α = 0,1), không phát hiện được khác biệt có ý nghĩa thống kê. Nhiễu: +0,40 đến +0,65 (α = 1) và +0,22 đến +0,30 (α = 0,1), CI > 0 ở mọi ε.

**Rò rỉ theo thẻ** (bước 1): XGBoost tập trung thấp hơn 0,004 AUPRC trên test tách theo thẻ [−0,008; −0,001], FedAvg −0,064 [−0,285; +0,158]. Rò rỉ nhỏ; dùng test ngẫu nhiên như ULB là chấp nhận được.

### Giới hạn (xem thêm LIMITATIONS.md)

- Khác giao thức ULB ở hai điểm: `min_legit` = 5 000 (bước 0) và MLP tập trung dừng sớm với trần 100 epoch (bước 1). MLP local dùng chung quy tắc với ULB (100 epoch cố định).
- Lợi ích của FL chỉ được chứng minh so với MLP local cùng kiến trúc. XGBoost local mạnh hơn MLP local rất nhiều trên Sparkov (0,77 so với 0,56 ở α = 100), và FedAvg 300 vòng chưa hơn nó ở mức α nào.
- Cấu hình DP lấy nguyên từ ULB, không tinh chỉnh lại; kết quả DP của Sparkov phản ánh cấu hình đó, không phải chi phí DP tốt nhất có thể đạt.
- Học chậm và chưa tới mức tiệm cận: FedAvg 300 vòng vẫn thấp hơn MLP tập trung 0,035 ở α = 100; ε = 8 và 4 còn tăng ở vòng 300; FedAvg E1 (100 vòng) chưa hội tụ.
- Ở α = 0,1, FedAvg rất bất ổn theo seed (off 300 vòng: 0,078 đến 0,642; std 0,23); seed 0 và 3 sụp ở mọi ε.
- 5 seed; Sparkov là dữ liệu mô phỏng với 999 thẻ.
