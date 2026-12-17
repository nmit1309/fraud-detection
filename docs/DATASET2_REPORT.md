# Dataset 2: Sparkov (kiểm tra tính khái quát của E1 và E3)

Trạng thái: **bước 0 (chuẩn bị dữ liệu) xong, chờ duyệt.** Chưa chạy thí nghiệm nào. Các mục E1, E3 và phần trả lời sẽ được bổ sung ở bước 1–3.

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

Dùng `src/partition.py` như ULB (5 ngân hàng, `min_size` 1000, `min20` giữ 20 ca gian lận mỗi ngân hàng). Phân vùng seed 0 lưu ở `data/partitions/sparkov/alpha_{a}[_min20]/bank_{i}/`; mã thí nghiệm tính lại bằng `data.load_splits`. Thống kê đủ mọi seed: `results/sparkov_partition_stats.csv`.

Seed 0, mỗi ngân hàng (train + val + test): số mẫu / số ca gian lận.

| variant | α | ngân hàng 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| min20 | 100 | 39 713 / 252 | 58 028 / 233 | 41 171 / 275 | 48 962 / 259 | 52 126 / 231 |
| min20 | 1 | 105 680 / 44 | 25 458 / 355 | 6 783 / 306 | 94 199 / 302 | 7 880 / 243 |
| min20 | 0,1 | 63 600 / 20 | 2 204 / 127 | 161 215 / 20 | **1 062 / 1 062** | 11 919 / 21 |
| pure | 100 | 39 714 / 253 | 58 026 / 231 | 41 173 / 277 | 48 963 / 260 | 52 124 / 229 |
| pure | 1 | 105 662 / 26 | 25 468 / 365 | 6 787 / 310 | 94 204 / 307 | 7 879 / 242 |
| pure | 0,1 | 63 580 / 0 | 2 193 / 116 | 161 195 / 0 | **1 133 / 1 133** | 11 899 / 1 |

Khoảng qua seed 0–4 (theo ngân hàng):

| variant | α | số mẫu nhỏ nhất – lớn nhất | gian lận nhỏ nhất – lớn nhất | gian lận trong test riêng, nhỏ nhất |
|---|---|---|---|---|
| min20 | 100 | 39 713 – 58 028 | 217 – 303 | 33 |
| min20 | 1 | 2 680 – 202 295 | 23 – 616 | 3 |
| min20 | 0,1 | 1 062 – 222 421 | 20 – 1 157 | 3 |
| pure | 100 | 39 714 – 58 026 | 214 – 307 | 32 |
| pure | 1 | 2 677 – 202 288 | 3 – 648 | 0 |
| pure | 0,1 | 1 133 – 222 492 | 0 – 1 236 | 0 |

**Vấn đề cần quyết định (α = 0,1):** Sparkov có nhiều gian lận hơn ULB (khoảng 1 250 ca trong phần train, ULB khoảng 390), nên chia Dirichlet theo nhãn có thể tạo ra một ngân hàng ≥ 1 000 mẫu gần như **chỉ có gian lận**: seed 0 có ngân hàng 3 với 0 giao dịch hợp lệ, seed 1 có ngân hàng 2 với 23 giao dịch hợp lệ (16 trong train). Ở α = 1 và 100 không có chuyện này (tỉ lệ gian lận lớn nhất 9,6 %, ít nhất 2 465 giao dịch hợp lệ mỗi ngân hàng). ULB không gặp vì không đủ gian lận để lấp một ngân hàng 1 000 mẫu.

Các lựa chọn (chưa áp dụng cái nào):
- **A (đề xuất):** thêm khoá OPTIONAL `min_legit` (mặc định 0, nên ULB không đổi). Với Sparkov, mỗi ngân hàng được giữ sẵn 1 000 giao dịch hợp lệ trước khi chia Dirichlet, đúng cách `min20` giữ gian lận (dùng `min_per_class` có sẵn trong `partition.py`). Phần giữ sẵn là 5 000/238 000 giao dịch hợp lệ, khoảng 2 %; độ lệch vẫn do α quyết định. Áp cho cả min20 và pure, và ghi vào LIMITATIONS.md là khác giao thức ULB.
- **B:** giữ nguyên phân vùng. Sửa local-only để ngân hàng chỉ có một lớp trả điểm số hằng (như ngân hàng không có gian lận), và ghi chú hai seed suy biến ở α = 0,1.

### Ước lượng thời gian

Đo trực tiếp (6 vòng DP, σ = 2, C = 3, batch 512, 1 luồng, máy rảnh; không phải thí nghiệm, không ghi kết quả): Sparkov 1,72 s/vòng (α = 1) và 1,67 s/vòng (α = 0,1); ULB cùng cấu hình 1,51 s/vòng. **Một lần chạy DP 300 vòng ≈ 8,5 phút** khi chạy riêng.

- Bước 2: 6 mức (off 300 vòng, clip-only, ε = 8, 4, 2, 1) × 2 α × 5 seed = 60 lần chạy. Với 12 tiến trình song song trên 16 luồng logic, giả sử mỗi lần chạy chậm đi 1,5–2 lần: khoảng 5 đợt × 13–17 phút ≈ **1–1,5 giờ**. Off nhanh hơn DP, nên đây là cận trên.
- Bước 1 (E1): 90 job (central, local, FedAvg 100 vòng không DP), cộng 10 lần kiểm tra rò rỉ: dưới 1 giờ.
- Tổng dưới 8 giờ, **không cần cắt lưới**.
