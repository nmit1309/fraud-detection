# E5–E6: Giá trị Shapley, quy tắc chia thưởng và động lực tham gia

- **E5**: giá trị mọi liên minh (FedAvg, không DP), Shapley chính xác, so 3 quy tắc chia thưởng (chia đều, theo kích thước, Shapley).
- **E6**: ngân hàng có muốn tham gia FL không, khi phải trả chi phí riêng tư c(ε) và chọn được mức ε. Không train: dùng `gain_global` đã đo ở E3 v2.

Quy ước giống E1–E4: test toàn cục cố định (`split_seed=2026`), seed 0–4, `min20`, mô hình ở **vòng cuối**, chỉ số là AUPRC trên test toàn cục. Kết quả: `results/e5_*.csv`, `results/e6_*.csv`, hình `figures/e5_shapley.*`, `figures/e6_participation.*`. Mọi bảng dưới đây in được bằng `python scripts/report_e5_e6.py` (xem mục Tái tạo).

### Tóm tắt cho Chóc

**E5**
1. **Shapley gần như chia đều.** Gini của phần chia Shapley là 0,035 / 0,071 / 0,173 (α = 100 / 1 / 0,1), so với 0,054 / 0,361 / 0,545 khi chia theo kích thước. Chia theo kích thước dồn tới 93 % phần thưởng cho một ngân hàng rất lớn nhưng gần như toàn giao dịch hợp lệ; Shapley cho ngân hàng đó phần âm.
2. Lý do Shapley gần đều: v(∅) ≈ 0,0017, còn **một ngân hàng tự train đã đạt 0,67–0,73**. Hạng tử "vào liên minh đầu tiên" (trọng số 1/5) chiếm **88–90 % tổng Shapley**. Vì vậy Shapley chủ yếu đo "tự train được tốt đến đâu" (tương quan hạng với v({i}) là 0,72–0,88), chứ không đo phần đóng góp cho hợp tác.
3. **Phần lợi ích thật sự do hợp tác nhỏ.** v(N) trừ liên minh một ngân hàng tốt nhất: +0,044 ± 0,012 ở α = 100 (5/5 seed), +0,020 ± 0,018 ở α = 1 (4/5), và −0,005 ± 0,044 ở α = 0,1 (4/5; seed 0 là −0,083). Ở α ≤ 1 viết "không phát hiện được lợi ích có ý nghĩa thống kê so với ngân hàng tốt nhất tự train".
4. **v(S) không đơn điệu.** 18 % / 24 % / 40 % đóng góp biên (khi vào một liên minh khác rỗng) là âm; ở 6 / 6 / 10 trên 25 cặp (ngân hàng, seed), bỏ ngân hàng đó ra khỏi liên minh đủ 5 lại làm AUPRC tăng. Có đúng một Shapley âm (α = 0,1, seed 0, ngân hàng 147 873 mẫu, 14 ca gian lận), khớp một phần với giả thuyết "bị lấn át" của E2.
5. Đóng góp (Shapley) và lợi ích nhận được (`gain_global` của E2) không đi cùng nhau: tương quan hạng −0,42 ở α = 1. Ngân hàng đóng góp nhiều thường được lợi ít. Đây là lý do cần cơ chế chuyển khoản, nhưng với 5 seed chỉ là mô tả.

**E6**
1. Không tính chi phí riêng tư (k = 0), số cặp (ngân hàng, seed) muốn tham gia đúng bằng số cặp `gain_global` > 0 của E3 v2: không DP 23/25 (α = 1) và 20/25 (α = 0,1); ε = 8 chỉ còn 14/25 và 15/25; ε ≤ 1 chỉ 1/25.
2. Khi chi phí tối đa k ≤ 0,05 (AUPRC), **mọi ngân hàng tham gia đều chọn không DP**, ở cả 3 dạng chi phí. Số tham gia giảm còn 14/25 (α = 1) và 16/25 (α = 0,1) ở k = 0,05.
3. **Ngân hàng chỉ tự chọn DP khi chi phí tuyến tính và k ≥ 0,1.** Với dạng log hoặc bão hoà, ε = 8 đã chịu 78–98 % chi phí tối đa, nên DP gần như không bao giờ được chọn. Kết luận "ngân hàng sẽ tự chọn DP" vì vậy phụ thuộc hoàn toàn vào dạng c(ε) giả định, không đến từ dữ liệu.
4. Khi k ≥ 0,2, chỉ còn 1–10/25 cặp tham gia. Ở α = 1 với dạng log hoặc bão hoà, cặp duy nhất còn lại là ngân hàng có MLP local sụp (AUPRC 0,0009): đó là hiện vật, không phải động lực thật.
5. Trong một seed, mọi ngân hàng nhận cùng một mô hình FL, nên quyết định chỉ phụ thuộc vào MLP local của ngân hàng tệ đến đâu. Ngân hàng ít ca gian lận được lợi nhiều nhất (tương quan hạng giữa `gain_global` và số ca gian lận khoảng −0,5).

## E5: giá trị liên minh và Shapley

### Thiết lập

- v(S) = `final_round_auprc` của FedAvg chỉ train trên các ngân hàng trong S, trên test toàn cục, vòng cuối (theo [HANDOFF_HUNG.md](HANDOFF_HUNG.md)). Không dùng `val_auprc` và không dùng AUPRC theo ngân hàng.
- Cấu hình FL lấy nguyên từ `configs/e1.yaml`: FedAvg, 100 vòng, 1 epoch cục bộ, Adam, lr = 1e-3, batch 512, **không DP**. `min20`, α ∈ {100; 1; 0,1}, seed 0–4.
- 32 liên minh (kể cả rỗng) × 5 seed × 3 α = **480 lần chạy** (`results/e5_coalitions.csv`). v(∅) = tỉ lệ gian lận của test toàn cục (0,0017).
- Shapley chính xác theo từng (α, seed), `src/shapley.py`. Kiểm tra tính hiệu quả: tổng Shapley = v(N) − v(∅) tới 1e-9 ở mọi ô.
- Ba quy tắc chia phần thưởng v(N) − v(∅): **chia đều** (1/5), **theo kích thước** (tỉ lệ `n_train`), **Shapley**.
- Kiểm tra chéo:
  - Shapley tính lại từ `e5_coalitions.csv` trùng `e5_shapley.csv` (lệch tối đa 8e-17);
  - v(N) trùng `final_round_auprc` của FedAvg E1 ở cả 15 ô (lệch tối đa 1,2e-8);
  - `n_train` trong `e5_bank_info.csv` trùng `e2_bank_gain.csv`.

### Giá trị liên minh theo kích thước

v(S) trung bình ± std trên mọi liên minh cùng kích thước và mọi seed (`results/e5_value_by_size.csv`):

| α | \|S\| = 1 | \|S\| = 2 | \|S\| = 3 | \|S\| = 4 | \|S\| = 5 (= FedAvg E1) |
|---|---|---|---|---|---|
| 100 | 0,728 ± 0,031 | 0,771 ± 0,022 | 0,790 ± 0,015 | 0,800 ± 0,015 | 0,806 ± 0,016 |
| 1 | 0,685 ± 0,070 | 0,728 ± 0,050 | 0,755 ± 0,033 | 0,771 ± 0,022 | 0,782 ± 0,020 |
| 0,1 | 0,670 ± 0,084 | 0,705 ± 0,077 | 0,707 ± 0,078 | 0,702 ± 0,115 | 0,741 ± 0,034 |

- Một ngân hàng đã đạt gần hết giá trị: bước từ ∅ (0,0017) lên |S| = 1 (+0,67 đến +0,73) lớn hơn ít nhất 15 lần mọi bước sau (≤ +0,044).
- Ở α = 0,1, |S| = 2 đến 4 đi ngang và rất phân tán. Có liên minh 4 ngân hàng chỉ đạt 0,28 (α = 0,1, seed 0, bỏ ngân hàng 1 ra).

### Lợi ích do hợp tác (so với ngân hàng tốt nhất tự train)

`results/e5_surplus.csv`. "Tốt nhất" và "trung bình" là v({i}) lớn nhất và trung bình qua 5 ngân hàng trong cùng seed.

| α | v(N) | v(N) − v({i}) tốt nhất | seed > 0 | v(N) − v({i}) trung bình | seed > 0 |
|---|---|---|---|---|---|
| 100 | 0,806 ± 0,016 | +0,044 ± 0,012 | 5/5 | +0,078 ± 0,016 | 5/5 |
| 1 | 0,782 ± 0,020 | +0,020 ± 0,018 | 4/5 | +0,098 ± 0,036 | 5/5 |
| 0,1 | 0,741 ± 0,034 | −0,005 ± 0,044 | 4/5 | +0,071 ± 0,043 | 5/5 |

Ở α = 0,1, seed 0 (cũng là seed có FedAvg thấp nhất ở E1/E2), ngân hàng 1 tự train đạt 0,771, còn cả 5 ngân hàng chỉ đạt 0,688. Bỏ seed 0 thì hiệu là +0,014 (4/4 seed > 0).

### Ba quy tắc chia thưởng

`results/e5_summary.csv`; Gini và tương quan hạng (Spearman) tính trong từng seed rồi lấy trung bình 5 seed.

| α | Gini: chia đều | Gini: theo kích thước | Gini: Shapley | Shapley lớn nhất − nhỏ nhất | ρ(Shapley, số ca gian lận) | ρ(Shapley, n_train) | Shapley nhỏ nhất | số Shapley < 0 |
|---|---|---|---|---|---|---|---|---|
| 100 | 0 | 0,054 | 0,035 | 0,029 | +0,31 | +0,08 | +0,139 | 0/25 |
| 1 | 0 | 0,361 | 0,071 | 0,058 | +0,48 | +0,02 | +0,083 | 0/25 |
| 0,1 | 0 | 0,545 | 0,173 | 0,146 | −0,12 | +0,16 | −0,024 | 1/25 |

Tỉ trọng mỗi ngân hàng nhận được (trên 25 cặp mỗi α):

| α | chia đều | theo kích thước | Shapley | \|Shapley − chia đều\| trung bình | \|Shapley − theo kích thước\| trung bình |
|---|---|---|---|---|---|
| 100 | 20 % | 15,7–25,6 % | 17,0–22,0 % | 0,009 | 0,016 |
| 1 | 20 % | 1,8–56,2 % | 11,0–26,7 % | 0,017 | 0,091 |
| 0,1 | 20 % | 0,6–93,1 % | −3,5–35,7 % | 0,037 | 0,156 |

Cách đọc:
- Hệ số Gini trong `src/run_e5.py` được tính trực tiếp trên giá trị Shapley thô (không cắt ngưỡng về $\ge 0$). Ở $\alpha = 0{,}1$ có 1/25 ô có Shapley âm (`−0,024`), nên giá trị `0,173` chỉ mang tính tham khảo vì Gini chuẩn giả định mọi phần tử không âm.
- Shapley gần chia đều hơn nhiều so với chia theo kích thước, và càng non-IID thì khoảng cách càng lớn. Trong hình [figures/e5_shapley.pdf](../figures/e5_shapley.pdf) (ô phải), các điểm Shapley nằm quanh 1/5 dù tỉ trọng train trải từ 0,6 % đến 93 %.
- Shapley không tăng theo kích thước (ρ ≈ 0). Ở α = 100 và 1, nó tăng theo số ca gian lận (ρ = 0,31 và 0,48). Ở α = 0,1 thì không (ρ = −0,12).
- Với 5 seed và 5 ngân hàng mỗi seed, mỗi tương quan hạng chỉ dựa trên 5 điểm, nên chỉ dùng để mô tả.

### Vì sao Shapley gần chia đều

Shapley của ngân hàng i là trung bình có trọng số của đóng góp biên v(C ∪ {i}) − v(C). Liên minh rỗng C = ∅ có trọng số 1/5, nên ta tách được:

φ_i = [v({i}) − v(∅)] / 5 + (phần còn lại).

`results/e5_decomposition.csv`, trung bình qua 25 cặp (ngân hàng, seed):

| α | Shapley trung bình | hạng tử [v({i}) − v(∅)]/5 | tỉ trọng hạng tử này trong tổng Shapley | ρ(Shapley, v({i})) |
|---|---|---|---|---|
| 100 | 0,161 | 0,145 | 90 % | 0,84 |
| 1 | 0,156 | 0,137 | 88 % | 0,72 |
| 0,1 | 0,148 | 0,134 | 90 % | 0,88 |

Vì một ngân hàng tự train đã đạt 0,67–0,73, và các ngân hàng không chênh nhau nhiều, khoảng 90 % Shapley là phần gần như bằng nhau "ai vào trước cũng mang lại ≈ 0,7". Phần còn lại, tức đóng góp cho hợp tác, chỉ khoảng 0,014–0,019 mỗi ngân hàng. Nếu bài báo muốn thưởng theo **đóng góp cho hợp tác**, nên cân nhắc lấy mốc v(∅) là mô hình tốt nhất tự train được thay vì điểm hằng. Đây là đề xuất, chưa chạy.

### Phụ lục: kiểm tra tính hợp lệ của Shapley (không train)

`scripts/e5_appendix.py` chỉ dùng lại 32 giá trị liên minh trong `results/e5_coalitions.csv`.

- **Người chơi vô dụng.** Thêm ngân hàng thứ 6 không góp gì (v(S ∪ {d}) = v(S)): Shapley của nó là đúng 0 ở 25/25 ô mỗi α, và phần của 5 ngân hàng còn lại không đổi. Chia đều cho nó 1/6 phần thưởng (0,12–0,13 AUPRC); chia theo kích thước cho nó 0 vì không có dữ liệu. Một ngân hàng có dữ liệu nhưng gửi lại mô hình toàn cục không phải người chơi vô dụng, vì FedAvg trọng số theo số mẫu bị làm loãng; trường hợp này chưa chạy.
- **Shapley Monte Carlo** (lấy mẫu hoán vị, 200 lần lặp mỗi mức) so với bản chính xác: sai số tuyệt đối trung bình 0,09 với 5 hoán vị, 0,03 với 50 và 0,01 với 500, tức 60 %, 20 % và 6 % của Shapley trung bình. Sai số lớn vì đóng góp biên ở đầu hoán vị (≈ 0,7) lớn hơn nhiều so với các vị trí sau (≈ 0,02). Với 5 ngân hàng, bản chính xác chỉ cần 32 liên minh, nên Monte Carlo chỉ có ích khi số ngân hàng lớn.
- Kết quả: `results/e5_appendix_dummy.csv`, `results/e5_appendix_montecarlo.csv`.

### Phụ lục: kiểm chứng tiên đề và xấp xỉ Monte Carlo cho Shapley (không train)

`scripts/e5_appendix.py` tái sử dụng trực tiếp 32 giá trị liên minh trong `results/e5_coalitions.csv`.

- **Kiểm chứng người chơi vô dụng (null-player check).** Thêm ngân hàng thứ 6 không đóng góp ($v(S \cup \{d\}) = v(S)$): Shapley của ngân hàng này bằng đúng `0` ở 5/5 seed cho mỗi $\alpha$ (15/15 ô), và giá trị Shapley của 5 ngân hàng gốc giữ nguyên tuyệt đối (`0,0`) ở 25/25 ô mỗi $\alpha$. Ngược lại, quy tắc chia đều vẫn cấp cho nó $1/6$ phần thưởng (trung bình `0,123` ở $\alpha = 0{,}1$, `0,130` ở $\alpha = 1$, và `0,134` ở $\alpha = 100$); chia theo kích thước cho `0` chỉ khi nó không có dữ liệu. Phép thử này xác nhận tính đúng đắn của cài đặt theo tiên đề Shapley, không thay thế cho kịch bản free-rider thực tế: một ngân hàng có dữ liệu ($n_d > 0$) nhưng gửi lại mô hình toàn cục vừa làm loãng cập nhật FedAvg trọng số theo số mẫu (khiến Shapley có thể âm), vừa vẫn nhận phần thưởng theo kích thước.
- **Shapley Monte Carlo ngây thơ** (lấy mẫu hoán vị **có hoàn lại**, 200 lần lặp mỗi mức, lưới $M \in \{5, 10, 20, 50, 100, 500\}$) so với Shapley chính xác — sai số tuyệt đối trung bình (AUPRC) và theo % phần Shapley trung bình:

| Số hoán vị ($M$) | $\alpha = 0{,}1$ | $\alpha = 1$ | $\alpha = 100$ |
| :--- | :---: | :---: | :---: |
| 5 | 0,0924 (62,7 %) | 0,0927 (59,4 %) | 0,0965 (60,0 %) |
| 50 | 0,0301 (20,4 %) | 0,0304 (19,5 %) | 0,0325 (20,2 %) |
| 500 | 0,0095 (6,4 %) | 0,0095 (6,1 %) | 0,0101 (6,3 %) |

Phương sai lớn bắt nguồn từ đóng góp biên ở vị trí đầu hoán vị ($\approx 0{,}7$) cao hơn hẳn các vị trí sau ($\approx 0{,}02$). Ngay cả khi $M = 500$ vượt quá tổng số $5! = 120$ hoán vị, lấy mẫu có hoàn lại ngây thơ vẫn còn sai số ~6 % (giảm theo $O(1/\sqrt{M})$). Với 5 ngân hàng, bản chính xác chỉ cần 32 liên minh nên vượt trội hoàn toàn; khi mở rộng sang số ngân hàng $N$ lớn hơn, sai số tương đối của MC ngây thơ tăng theo $\sqrt{N/M}$, nên cần các biến thể giảm phương sai (như lấy mẫu phân tầng theo kích thước liên minh) thay vì MC ngây thơ.
- Kết quả: `results/e5_appendix_dummy.csv`, `results/e5_appendix_montecarlo.csv`.

### Đóng góp biên âm

| α | tỉ lệ đóng góp biên âm (C ≠ ∅, 375 giá trị) | bỏ ra khỏi liên minh đủ 5 làm AUPRC tăng | khoảng đóng góp khi vào cuối (leave-one-out) |
|---|---|---|---|
| 100 | 18,1 % | 6/25 | −0,016 đến +0,026 |
| 1 | 24,0 % | 6/25 | −0,012 đến +0,058 |
| 0,1 | 39,5 % | 10/25 | −0,043 đến +0,410 |

Trường hợp Shapley âm duy nhất (α = 0,1, seed 0):

| ngân hàng | n_train | ca gian lận | v({i}) | Shapley | chia đều | theo kích thước | leave-one-out | `gain_global` (E2) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 428 | 17 | 0,713 | 0,154 | 0,137 | 0,006 | +0,082 | +0,687 |
| 1 | 1 297 | 42 | 0,771 | 0,245 | 0,137 | 0,006 | +0,410 | +0,673 |
| 2 | 7 134 | 14 | 0,739 | 0,163 | 0,137 | 0,031 | +0,121 | +0,090 |
| 3 | 147 873 | 14 | 0,452 | **−0,024** | 0,137 | **0,639** | −0,038 | −0,068 |
| 4 | 1 149 | 177 | 0,698 | 0,148 | 0,137 | 0,005 | +0,146 | −0,054 |

Ngân hàng 3 chiếm 93 % dữ liệu train nhưng chỉ có 14 ca gian lận. Với FedAvg trọng số theo số mẫu, nó kéo mô hình chung về phía giao dịch hợp lệ: thêm nó vào liên minh 4 ngân hàng còn lại làm AUPRC giảm 0,038. Chia theo kích thước cho nó 0,639, tức 93 % phần thưởng; Shapley cho nó phần âm. Điều này khớp với giả thuyết "bị lấn át" ở E2, nhưng chỉ là một ô.

### Đóng góp và lợi ích nhận được

| α | ρ(Shapley, `gain_global` E2) | ρ(v({i}), MLP local E1) | v({i}) − MLP local E1 (trung bình) |
|---|---|---|---|
| 100 | −0,14 | +0,28 | +0,027 |
| 1 | −0,42 | +0,34 | +0,011 |
| 0,1 | +0,20 | −0,22 | +0,122 |

- Ở α = 1, ngân hàng có Shapley cao thường có `gain_global` thấp: ngân hàng mạnh đóng góp nhiều nhưng được lợi ít. Đó là lý do có thể cần chuyển khoản giữa ngân hàng (U_i có thành phần t_i trong `src/utility.py`), nhưng phần này chưa nối với số thật.
- **Lưu ý quan trọng**: v({i}) (FedAvg một ngân hàng, 100 epoch, không dừng sớm) **không phải** MLP local của E1/E2 (dừng sớm theo val của chính ngân hàng, patience 5, tối đa 30 epoch). Ở α = 0,1, v({i}) cao hơn MLP local trung bình 0,12 và thứ hạng thậm chí ngược chiều (ρ = −0,22). Vì vậy "tự train" trong Shapley và "tự train" trong `gain_global` (E2, E6) là hai mốc khác nhau.

## E6: động lực tham gia theo ε và chi phí riêng tư

### Thiết lập

- Với mỗi (α, seed, ngân hàng) và mỗi lựa chọn ε ∈ {0,5; 1; 2; 4; 8; ∞}:

  U = `gain_global`(ε) − c(ε; k).

  `gain_global`(ε) lấy từ `results/e3_v2_bank_gain.csv`: AUPRC test toàn cục của FedAvg + DP (E3 v2: 300 vòng, C = 3, lr = 1e-3, δ = 1e-6) trừ AUPRC của MLP local E1. ε = ∞ là FedAvg không DP với **cùng cấu hình 300 vòng** (`off_same_cfg`), không phải FedAvg E1 100 vòng.
- Ngân hàng tham gia nếu có ít nhất một ε với U > 0, và chọn ε có U lớn nhất. Không tham gia thì U = 0.
- **Chi phí riêng tư** c(ε; k) (`src/privacy_cost.py`): tăng theo ε, c(0) = 0, và c = k ở mốc `eps_cap` = 16. Mốc này lớn hơn ε lớn nhất trong lưới, nên không DP (ε = ∞, bị chặn tại 16) chịu đủ k, còn ε = 8 chịu ít hơn. k ∈ {0; 0,02; 0,05; 0,1; 0,2; 0,4}, cùng đơn vị AUPRC. Ba dạng, giá trị c/k:

| dạng | ε = 0,5 | 1 | 2 | 4 | 8 | ∞ |
|---|---|---|---|---|---|---|
| tuyến tính | 0,031 | 0,062 | 0,125 | 0,250 | 0,500 | 1 |
| log | 0,143 | 0,245 | 0,388 | 0,568 | 0,776 | 1 |
| bão hoà (τ = 2) | 0,221 | 0,394 | 0,632 | 0,865 | 0,982 | 1 |

- α ∈ {1; 0,1} (E3 v2 không có α = 100), 25 cặp (ngân hàng, seed) mỗi α. Không train. Chạy lại `src/run_e6.py` cho kết quả trùng tuyệt đối các file `e6_*.csv` hiện có.

### Không có chi phí riêng tư (k = 0)

Số cặp có U > 0 ở từng ε cố định (`results/e6_k0_by_eps.csv`), bằng đúng số cặp `gain_global` > 0 ở E3 v2:

| α | ε = 0,5 | 1 | 2 | 4 | 8 | ∞ (không DP, 300 vòng) |
|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 10 | 12 | 14 | 23 |
| 0,1 | 1 | 1 | 6 | 11 | 15 | 20 |

Ở α = 0,1, ε ≤ 2 là lợi ích đo **trong ngân sách 300 vòng** (các lần chạy đó chưa hội tụ, xem E3). Cặp duy nhất được lợi ở ε ≤ 1 là:
- α = 1, seed 0, ngân hàng 3 (2 855 mẫu, 17 ca gian lận): MLP local sụp (AUPRC 0,0009), nên mô hình nào cũng hơn;
- α = 0,1, seed 4, ngân hàng 0: MLP local cũng sụp (0,0009), còn FL + DP cũng gần như sụp, lợi ích chỉ 1e-4.

### Chọn ε tốt nhất (`results/e6_best_choice.csv`)

Số cặp tham gia (trên 25), trong ngoặc là ε được chọn:

**α = 1**

| k | tuyến tính | log | bão hoà |
|---|---|---|---|
| 0 | 23 (∞) | 23 (∞) | 23 (∞) |
| 0,02 | 19 (∞) | 19 (∞) | 19 (∞) |
| 0,05 | 14 (∞) | 14 (∞) | 14 (∞) |
| 0,1 | 8 (6 × ε = 4, 2 × ∞) | 6 (∞) | 6 (∞) |
| 0,2 | 7 (4 × ε = 2, 3 × ε = 4) | 2 (ε = 2) | 1 (ε = 2) |
| 0,4 | 3 (ε = 2) | 1 (ε = 1) | 1 (ε = 1) |

**α = 0,1**

| k | tuyến tính | log | bão hoà |
|---|---|---|---|
| 0 | 20 (∞) | 20 (∞) | 20 (∞) |
| 0,02 | 19 (∞) | 19 (∞) | 19 (∞) |
| 0,05 | 16 (∞) | 16 (∞) | 16 (∞) |
| 0,1 | 13 (3 × ε = 4, 10 × ∞) | 13 (∞) | 13 (∞) |
| 0,2 | 10 (3 × ε = 2, 1 × ε = 4, 1 × ε = 8, 5 × ∞) | 9 (2 × ε = 2, 7 × ∞) | 7 (∞) |
| 0,4 | 9 (3 × ε = 2, 4 × ε = 4, 2 × ∞) | 4 (2 × ε = 4, 2 × ∞) | 4 (∞) |

Cách đọc:
- **k ≤ 0,05**: mọi dạng chi phí cho cùng kết quả, mọi ngân hàng tham gia đều chọn không DP. Lý do: mất AUPRC do DP (0,05 ở α = 1, 0,15 ở α = 0,1 khi đi từ không DP sang ε = 8, theo E3) lớn hơn chi phí riêng tư tiết kiệm được.
- **k = 0,1**: tức chi phí riêng tư tối đa xấp xỉ lợi ích trung vị của FL ở E2 (0,08–0,11). Chỉ dạng tuyến tính làm DP hấp dẫn (ε = 4 rẻ hơn không DP 0,075). Với log hoặc bão hoà, ε = 4 chỉ rẻ hơn 0,01–0,04 nên không bù được phần AUPRC mất.
- **k ≥ 0,2**: đa số rút lui. Ở α = 1, log và bão hoà, cặp còn lại duy nhất là ngân hàng có MLP local sụp ở trên (chọn ε = 1 hoặc 2 vì chỉ cần U > 0).
- Ở α = 0,1, cùng k thì nhiều cặp tham gia hơn α = 1 (13 so với 6–8 ở k = 0,1), vì MLP local ở α = 0,1 yếu hơn nên lợi ích lớn hơn.
- Hình [figures/e6_participation.pdf](../figures/e6_participation.pdf): tỉ lệ cặp có U > 0 ở từng ε cố định, mỗi đường một k, mỗi ô một (α, dạng chi phí). Với tuyến tính và k ≥ 0,1, đường có đỉnh ở giữa (ε = 2–4); với log và bão hoà, đường gần như luôn cao nhất ở ε = ∞.

### Ngân hàng nào tham gia

Trong một seed, mọi ngân hàng được chấm cùng một mô hình FL trên cùng test toàn cục, nên `gain_global`(ε) = AUPRC_FL(ε) − AUPRC_local,i. Thứ hạng giữa các ngân hàng trong một seed vì vậy **không đổi theo ε**: ai tham gia chỉ phụ thuộc vào MLP local của ngân hàng đó tệ đến đâu. σ_i lớn của ngân hàng nhỏ (E3) chỉ ảnh hưởng qua AUPRC_FL chung. Tương quan hạng giữa `gain_global` và số ca gian lận trong train là −0,52 (α = 1) và −0,49 (α = 0,1). Ở ε = 8, số ca gian lận trung vị của cặp tham gia so với không tham gia là 29,5 so với 64 (α = 1) và 15 so với 76 (α = 0,1).

## Hình

- [figures/e5_shapley.pdf](../figures/e5_shapley.pdf) (mới): ô trái là v(S) theo |S| (mean ± std qua mọi liên minh và seed; không vẽ v(∅) ≈ 0,0017); ô phải là tỉ trọng Shapley so với tỉ trọng train, thang log, có đường chia đều (1/5) và đường chia theo kích thước.
- [figures/e6_participation.pdf](../figures/e6_participation.pdf): tỉ lệ cặp (ngân hàng, seed) có U > 0 theo ε, mỗi đường một k.

## Hạn chế

- **E5 không có DP.** Shapley với DP chưa tính: mỗi lần chạy DP 300 vòng mất 25–35 phút, nên 31 liên minh × 5 seed × 2 α là ngoài khả năng trước buổi báo cáo. E5 và E6 vì vậy chưa nối với nhau: E6 chưa có chuyển khoản theo Shapley (t_i trong `src/utility.py` vẫn dùng số giả).
- **Hai mốc "tự train" khác nhau.** E5 dùng v({i}) = FedAvg một ngân hàng, 100 vòng, không dừng sớm. E2 và E6 dùng MLP local E1 (dừng sớm). Ở α = 0,1 hai mốc lệch trung bình 0,12 và thứ hạng ngược chiều.
- **E5 dùng cấu hình E1 (100 vòng), E6 dùng E3 v2 (300 vòng).** Mốc không DP của E6 là off 300 vòng (23/25 và 20/25 cặp được lợi), hơi khác E2 (24/25 và 21/25).
- **AUPRC không cộng được.** Tổng v({i}) qua 5 ngân hàng là 3,35–3,64, gấp hơn 4 lần v(N). Không có cách chia v(N) nào cho mỗi ngân hàng ít nhất v({i}), tức lõi (core) của trò chơi rỗng. Phần thưởng của 3 quy tắc nên đọc là **tỉ trọng tương đối**, không phải khoản bù cho ngân hàng.
- **`bank_id` không phải cùng một ngân hàng qua các seed** (mỗi seed chia Dirichlet lại). `results/e6_bank_gain_mean.csv` lấy trung bình theo `bank_id` qua seed, nên các dòng của nó **không** mô tả một ngân hàng cụ thể; không dùng file này trong bài. Muốn mô tả theo ngân hàng thì nhóm theo đặc điểm (số mẫu, số ca gian lận), như mục "Ngân hàng nào tham gia".
- **c(ε) và k là giả định mô hình**, không đo từ dữ liệu. Mốc chuẩn hoá `eps_cap` = 16 cũng là một lựa chọn: nó quyết định chi phí của không DP so với ε = 8. Kết luận ở mục 3 của Tóm tắt E6 phụ thuộc trực tiếp vào lựa chọn này.
- **E6 là quyết định "vào liên minh 5 ngân hàng hay không"**, với mọi ngân hàng cùng ε. Không mô phỏng việc một ngân hàng rời đi làm liên minh và mô hình thay đổi (cần train lại), không tìm cân bằng, và không cho mỗi ngân hàng một ε riêng (dù `target_epsilon` đã hỗ trợ list).
- 5 seed: mọi số đếm và tương quan hạng chỉ để mô tả. Các cặp (ngân hàng, seed) trong cùng seed dùng chung một mô hình nên không độc lập; không tính CI trên 25 cặp.
- Test toàn cục chỉ có 95 ca gian lận và cố định cho mọi seed (xem LIMITATIONS.md).

## Tái tạo

```
$env:PYTHONIOENCODING = "utf-8"
python src/run_e5.py --smoke
python src/run_e5.py --jobs 5
python src/run_e6.py --smoke
python src/run_e6.py
python scripts/report_e5_e6.py
python scripts/e5_appendix.py



```

- `src/run_e5.py` đọc `configs/e5.yaml` (kế thừa `e1.yaml`), train 480 liên minh rồi ghi `results/e5_coalitions.csv`, `e5_bank_info.csv`, `e5_shapley.csv`, `e5_rules.csv`, `e5_summary.csv`. Liên minh đã xong được bỏ qua khi chạy lại; `--parts shapley rules` tính lại từ CSV, không train. Thời gian theo HANDOFF: khoảng 15 phút cho mỗi α với 5 tiến trình.
- `src/run_e6.py` đọc `configs/e6.yaml` và `results/e3_v2_bank_gain.csv`, ghi `results/e6_participation.csv`, `e6_best_choice.csv`, `e6_bank_gain_mean.csv` và `figures/e6_participation.*`. Không train, vài giây.
- `scripts/report_e5_e6.py` (mới) chỉ đọc CSV. Nó kiểm tra lại Shapley, v(N) so với E1 và số cặp k = 0 so với E3 v2, in mọi bảng phụ ở trên, rồi ghi `results/e5_decomposition.csv`, `e5_surplus.csv`, `e5_value_by_size.csv`, `e6_k0_by_eps.csv` và `figures/e5_shapley.*`.
- `scripts/e5_appendix.py` đọc `results/e5_coalitions.csv` (không train), kiểm chứng người chơi vô dụng và sai số Shapley Monte Carlo rồi ghi `results/e5_appendix_dummy.csv`, `results/e5_appendix_montecarlo.csv`.