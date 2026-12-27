# Sửa số trong bản Word (bản 23/12/2026)

> Sinh tự động bằng `python scripts/manuscript_fixes.py` từ `results/`, không sửa tay. Cột "Cũ" chép nguyên cụm chữ trong bản Word để tìm bằng Ctrl+F.

**Vì sao số đổi.** Ngày 23/12 mốc tự train đổi từ MLP dừng sớm sang MLP 100 epoch cố định, vì 5 lần train cũ bị hỏng (AUPRC gần 0). Mọi số *so với tự train* đổi theo. Số của FedAvg, FedProx, DP, E4 và bảng giá trị liên minh của E5 **không đổi**.

**Bốn thay đổi lớn nhất**

1. FedAvg hơn tự train khoảng 0,06 AUPRC, không phải 0,10–0,19. Ở α = 0,1 chưa có ý nghĩa thống kê.
2. FL có DP: chỉ ô α = 1, ε = 8 còn ngang tự train. Không mức ε nào cho thấy lợi ích có ý nghĩa thống kê, và ở ε ≤ 2 thì thấp hơn tự train.
3. Mục 7.4 và 7.4.1 đổi gần hết số, nên thay cả mục. Có thêm kết quả mới: ngân hàng rời đi thì liên minh train lại, và liên minh tan rã từ k = 0,1. Có DP thì ở α = 0,1 liên minh tan rã ngay cả khi k = 0.
4. Hai bộ dữ liệu giờ dùng chung một mốc tự train, nên bỏ các đoạn nói hai bên khác số epoch.

**Độ dài.** Ghép thử chữ của bản 23/12 với hình và bảng mới thì thân bài dài khoảng 11 trang, chưa có tóm tắt và kết luận. Thêm hai phần đó thì khoảng 11,5–11,8 trang, giới hạn là 12. Vì vậy phần chữ không nên dài hơn bản 23/12.

## 1. Thay cả mục

| Trong bản Word | Thay bằng | Ghi chú |
|---|---|---|
| 7.3 (E5) | `paper/sections/06e-e5.tex` | Kiểm tra cài đặt và Monte Carlo chuyển xuống phụ lục |
| 7.4 (E6): định nghĩa U, c(ε; k), ba dạng chi phí | `paper/sections/05b-dong-luc.tex` | Mục Method mới, "Động lực tham gia" |
| 7.4 (E6): kết quả | `paper/sections/06f-e6.tex` | Có thêm vòng lặp tham gia |
| 7.4.1 (free-rider) | `paper/sections/06g-free-rider.tex` | |
| Mọi bảng số trong mục 6 và 7 | `paper/tables/` | Bảng 2 và 3 gộp làm một. Chỉ cần gọi `\ref`, xem phần 5 |
| Mọi hình | `paper/figures/` | Hình 12 (free-rider) đã chuẩn hóa style |

## 2. Sửa từng chỗ

### Mục 2: Introduction

| Cũ | Mới | Nguồn |
|---|---|---|
| hơn mô hình cục bộ từ 0,10 đến 0,19 AUPRC khi α giảm từ 100 xuống 0,1 | hơn mô hình tự train khoảng 0,06 AUPRC ở cả ba mức α (0,062; 0,066 và 0,056); ở α = 0,1 chưa có ý nghĩa thống kê, CI 95 % [−0,011; 0,122] | `fl_vs_local.csv` |
| 0,806 ± 0,016 so với 0,795 ± 0,028 | Số đúng, nhưng 0,795 là trung bình gộp cả ba α. Riêng α = 100 là 0,773 ± 0,036 (Bảng 1). Chọn một và ghi rõ | `e1_central_pooled.csv` |
| (+0,28 và +0,25 AUPRC với FedAvg 300 vòng | (+0,23 và +0,20 AUPRC với FedAvg 300 vòng | `fl_vs_local.csv` |
| FedAvg hơn mô hình cục bộ 0,10–0,19 AUPRC ở cả ba mức | FedAvg hơn mô hình tự train khoảng 0,06 AUPRC, có ý nghĩa thống kê ở α = 100 và 1 | `fl_vs_local.csv` |
| (FedAvg 300 vòng: +0,28 và +0,25 AUPRC) | (FedAvg 300 vòng: +0,23 và +0,20 AUPRC) | `fl_vs_local.csv` |
| ngân hàng đóng góp nhiều nhưng được lợi ít là nhóm ít muốn ở lại nhất | Vẫn đúng (0/5 và 0/5 cặp ở lại khi k = 0,1), nhưng phần lớn do cách chia nhóm. Nên thay bằng kết quả vòng lặp: từ k = 0,1 liên minh tan rã ở cả ba mức α (không DP); có DP thì ở α = 0,1 tan rã ngay cả khi k = 0 | `e6_free_rider.csv`, `e6_loop_summary.csv` |

### Mục 3 và 4: ký hiệu

| Cũ | Mới | Nguồn |
|---|---|---|
| với mỗi lớp k, tỉ lệ p_k | Đổi chỉ số lớp sang y (p_y), vì k là mức chi phí riêng tư ở E6 | `05b-dong-luc.tex` |
| trung bình của K bản cập nhật; với K = 5 | N bản cập nhật; với N = 5. Tương tự, trọng số 1/K (mục 4 và 6.3) thành 1/N | Mục 3.1 đã dùng N = 5 |
| được định nghĩa ở mục 7.4 | được định nghĩa ở mục Động lực tham gia (`\ref{sec:incentive}`) | `05b-dong-luc.tex` |

### Mục 6.1 và 6.2: E1, E2

| Cũ | Mới | Nguồn |
|---|---|---|
| 0,701 ± 0,022 | 0,744 ± 0,006 (tự train, α = 100) | `e1_local_ep100_runs.csv` |
| 0,674 ± 0,066 | 0,716 ± 0,020 (tự train, α = 1) | như trên |
| 0,547 ± 0,088 | 0,685 ± 0,029 (tự train, α = 0,1) | như trên |
| FedAvg hơn mô hình cục bộ khoảng 0,105 AUPRC | FedAvg hơn mô hình tự train 0,062 AUPRC, CI 95 % [0,039; 0,085] | `fl_vs_local.csv` |
| (1) FL có ích ở mọi mức non-IID: FedAvg hơn mô hình cục bộ từ 0,10 đến 0,19 AUPRC | (1) FedAvg hơn mô hình tự train 0,062; 0,066 và 0,056 AUPRC ở α = 100, 1 và 0,1; ở α = 0,1 không phát hiện được lợi ích có ý nghĩa thống kê (CI 95 % [−0,011; 0,122]). FedProx hơn tự train 0,061; 0,090 và 0,086, CI trên 0 ở cả ba mức | `fl_vs_local.csv` |
| 25/25, 24/25 và 21/25 cặp | 25/25, 21/25 và 20/25 cặp | `fl_vs_local.csv` |
| *(nên thêm)* | So với XGBoost tự train, FedAvg hơn 0,027; 0,028 và 0,074, chưa có ý nghĩa thống kê sau hiệu chỉnh Holm (CI, p và p Holm ở bảng phụ lục `e2_gain`). Người phản biện dễ hỏi câu này | `fl_vs_local.csv` |

### Mục 6.3: ngân hàng nào không được lợi

| Cũ | Mới | Nguồn |
|---|---|---|
| các điểm âm của gain_global hầu hết nằm ở α = 0,1 và thuộc ngân hàng có nhiều gian lận (177–207 ca) | có 9 điểm âm trên 75: 5 ở α = 0,1 (ngân hàng có 17; 42; 177; 204 và 207 ca gian lận) và 4 ở α = 1 (45; 63; 64 và 128 ca); thấp nhất là −0,052 | `e2_bank_gain.csv` |

### Mục 6.4: E3, cột "Hiệu so với local"

Cột AUPRC, ngân hàng tệ nhất và số lần sụp giữ nguyên. Nguồn: `e3_v2_vs_local.csv`.

| Mức riêng tư | α = 1: cũ | mới | CI 95 % mới | α = 0,1: cũ | mới | CI 95 % mới |
|---|---|---|---|---|---|---|
| không DP (300 vòng) | +0,092 | +0,049 | [+0,029; +0,069] | +0,194 | +0,056 | [−0,011; +0,123] |
| chỉ cắt | +0,083 | +0,040 | [+0,031; +0,049] | +0,175 | +0,037 | [−0,040; +0,113] |
| ε = 8 | +0,045 | +0,002 | [−0,016; +0,020] | +0,047 | −0,091 | [−0,344; +0,161] |
| ε = 4 | +0,028 | −0,015 | [−0,032; +0,002] | −0,032 | −0,170 | [−0,519; +0,178] |
| ε = 2 | +0,009 | −0,034 | [−0,056; −0,012] | −0,330 | −0,468 | [−0,867; −0,069] |
| ε = 1 | −0,138 | −0,181 | [−0,327; −0,035] | −0,429 | −0,567 | [−0,922; −0,212] |
| ε = 0,5 | −0,582 | −0,624 | [−0,849; −0,399] | −0,546 | −0,684 | [−0,720; −0,648] |

### Mục 6.4: phần chữ

| Cũ | Mới | Nguồn |
|---|---|---|
| Ở α = 1 với ε ≥ 2 và ở α = 0,1 với ε = 8, trung bình FedAvg + DP cao hơn MLP local | Chỉ ở α = 1 với ε = 8, trung bình FedAvg có DP còn cao hơn MLP tự train (+0,002). Ở ε ≤ 2, CI 95 % nằm hẳn dưới 0 ở cả hai mức α (riêng α = 1, ε = 2 thì CI chứa 0 nếu lấy mốc 300 epoch) | `e3_v2_vs_local.csv`, `e3_v2_vs_local_ep300.csv` |
| nhiều nhất chỉ 15/25 cặp (ngân hàng, hạt giống) được lợi, so với 20–24/25 khi không DP | nhiều nhất chỉ 12/25 cặp (α = 1, ε = 8) và 7/25 cặp (α = 0,1, ε = 8) được lợi, so với 20/25 ở mỗi mức khi không DP (300 vòng) | `e3_v2_vs_local.csv` |
| CI rộng khoảng ±0,09 (α = 1) và ±0,15–0,25 (α = 0,1), nên cần nhiều hạt giống hơn để phân biệt mức chênh 0,03–0,05 | CI rộng khoảng ±0,02 ở α = 1 (ε ≥ 2) nhưng ±0,25 đến ±0,40 ở α = 0,1 (ε ≥ 1), nên ở α = 0,1 cần nhiều hạt giống hơn | `e3_v2_vs_local.csv` |
| *(nên thêm)* | So với XGBoost tự train, FedAvg có DP thấp hơn ở mọi ε hữu hạn: α = 1: −0,035; −0,052 và −0,071; α = 0,1: −0,073; −0,152 và −0,450 ở ε = 8, 4 và 2. Sau hiệu chỉnh Holm, khác biệt có ý nghĩa thống kê từ ε ≤ 2. CI và p ở bảng phụ lục `e3_xgb` | `e3_v2_vs_local_xgb_local.csv` |

### Mục 7.1 và 7.2: hai bảng danh sách

| Cũ | Mới | Nguồn |
|---|---|---|
| U = gain_global(ε) − c(ε; k), không train | U = gain_global(ε) − c(ε; k). Quyết định tĩnh không train thêm; vòng lặp tham gia train lại các liên minh nhỏ hơn | `docs/E6_LOOP_REPORT.md` |
| Chờ Hùng chuẩn hóa style | Xong | `paper/figures/e6_free_rider.pdf` |

### Mục 7.4: E6

Nếu vẫn giữ bản Word thì thay bảng tham gia bằng bảng này (số cặp trên 25: tuyến tính / log / bão hòa). Nguồn: `e6_best_choice.csv`.

| α | k = 0 | k = 0,02 | k = 0,05 | k = 0,1 | k = 0,2 | k = 0,4 |
|---|---|---|---|---|---|---|
| 1 | 20 / 20 / 20 | 15 / 15 / 15 | 12 / 12 / 12 | 6 / 5 / 5 | 3 / 2 / 0 | 2 / 0 / 0 |
| 0,1 | 20 / 20 / 20 | 15 / 15 / 15 | 11 / 11 / 11 | 4 / 4 / 4 | 4 / 3 / 2 | 3 / 1 / 0 |

### Mục 7.3 và 7.4: phần chữ

| Cũ | Mới | Nguồn |
|---|---|---|
| chiếm 88–90 % tổng Shapley | chiếm 87,5–90,4 % tổng Shapley | `e5_decomposition.csv` |
| là −0,42 ở α = 1: ngân hàng đóng góp nhiều thường được lợi ít | là −0,86 ở α = 1, nhưng phần lớn do cách tính (cả hai đều dựa trên khả năng tự train), nên không dùng làm bằng chứng | `e5_gain_correlation.csv` |
| tức khoảng 60 %, 20 % và 6 % | tức khoảng 61 %; 20 % và 6 % | `e5_appendix_montecarlo.csv` |
| không DP là 23/25 (α = 1) và 20/25 (α = 0,1); ε = 8 chỉ còn 14/25 và 15/25; ε ≤ 1 chỉ còn 1/25 | không DP là 20/25 và 20/25; ε = 8 chỉ còn 12/25 và 7/25; ε = 1 còn 1/25 ở mỗi mức; ε = 0,5 không còn cặp nào | `e6_k0_by_eps.csv` |
| Ngân hàng chỉ tự chọn DP khi chi phí tuyến tính và k ≥ 0,1 | Ngân hàng chỉ chọn DP khi k ≥ 0,1, chủ yếu với chi phí tuyến tính (18/22 lựa chọn, so với 7/26 ở hai dạng kia) | `e6_choice_pairs.csv` |
| chỉ còn 1–10 trong 25 cặp tham gia | chỉ còn 0–4 trong 25 cặp tham gia. Bỏ câu về ngân hàng có MLP local sụp, vì không còn ô sụp nào | `e6_best_choice.csv` |
| số ca gian lận khoảng −0,5 | số ca gian lận là −0,60 (α = 1) và −0,35 (α = 0,1) | `e2_bank_gain.csv` |

### Mục 7.4.1: free-rider

| Cũ | Mới | Nguồn |
|---|---|---|
| free-rider là ngân hàng nhỏ và tự train yếu | Không còn đúng. 3 trong 5 cặp cũ là lần train hỏng. Nhóm mới có 6 cặp, trung vị 44 246,5 mẫu, AUPRC tự train 0,620, lợi ích +0,124 | `e6_free_rider_groups.csv` |
| Cả 5 cặp còn tham gia ở k = 0,05; 0,1 và 0,2 | Ở k = 0,1 còn 2/6 (α = 0,1) và 3/5 (α = 1) | `e6_free_rider.csv` |
| là ngân hàng lớn, tự train đã tốt | Bỏ chữ "lớn": ở α = 0,1 trung vị số mẫu của hai nhóm bằng nhau (43 899 và 44 246,5) | `e6_free_rider_groups.csv` |
| là +0,10 (α = 0,1) và +0,06 (α = 1) | là −0,42 (α = 0,1) và −0,16 (α = 1), dấu đổi theo mốc tự train nên chưa kết luận được | `e6_baseline_sensitivity.csv` |
| Mỗi nhóm chỉ có 3–5 cặp | Mỗi nhóm chỉ có 5–6 cặp | `e6_free_rider_groups.csv` |

### Mục 7.6: Sparkov

| Cũ | Mới | Nguồn |
|---|---|---|
| (2) Trần 100 epoch cho MLP tập trung và MLP local thay cho 30 | Chỉ còn đúng cho MLP **tập trung** (dừng sớm, trần 100 ở Sparkov, trần 30 ở ULB). MLP tự train của cả hai bộ giờ đều là 100 epoch cố định | `LIMITATIONS.md` |
| Mốc "tự train" không thống nhất giữa hai bộ. | Bỏ cả đoạn |  |
| MLP local và MLP tập trung của Sparkov dùng trần 100 epoch, của ULB trần 30 | MLP tập trung dừng sớm, trần 100 epoch ở Sparkov và 30 ở ULB; MLP tự train 100 epoch cố định ở cả hai bộ | `LIMITATIONS.md` |
| 0,505 ± 0,043 / 0,406 ± 0,050 / 0,225 ± 0,080 (Bảng 7, MLP local) | 0,556 ± 0,031 / 0,453 ± 0,054 / 0,282 ± 0,084 | `e1_sparkov_local_ep100_runs.csv` |
| +0,280 [+0,236; +0,325] ở α = 100 (25/25 | +0,230 [+0,197; +0,263] ở α = 100 (25/25 | `fl_vs_local.csv` |
| +0,248 [+0,104; +0,391] ở α = 1 (23/25) | +0,201 [+0,096; +0,307] ở α = 1 (23/25) | `fl_vs_local.csv` |
| +0,100 [−0,148; +0,347] ở α = 0,1 (20/25) | +0,043 [−0,159; +0,245] ở α = 0,1 (16/25) | `fl_vs_local.csv` |
| Trên ULB, lợi ích ở α = 0,1 có ý nghĩa (+0,194) | Trên ULB, lợi ích ở α = 0,1 cũng chưa có ý nghĩa thống kê (+0,056) | `e3_v2_vs_local.csv` |
| hiệu nhỏ hơn: +0,139, +0,150 và +0,050 | hiệu nhỏ hơn: +0,088; +0,103 và −0,007 | `fl_vs_local.csv` |
| 0,674 / 0,406 / 0,547 / 0,225 (Bảng 8, MLP local) | 0,716 / 0,453 / 0,685 / 0,282 | như Bảng 1 và 7 |
| chỉ 3–6/25 cặp (α = 1) và 5–12/25 cặp (α = 0,1) | chỉ 0–5/25 cặp (α = 1) và 0–5/25 cặp (α = 0,1) | `e3_sparkov_vs_local.csv` |
| các hiệu +0,280, +0,248, +0,100 của Sparkov | các hiệu +0,230; +0,201 và +0,043 của Sparkov | `fl_vs_local.csv` |
| hơn MLP local +0,092 và +0,194 | hơn MLP tự train +0,049 và +0,056 | `e3_v2_vs_local.csv` |
| Report Sparkov cũng có bảng phụ lục với FedAvg 100 vòng và MLP trần 30; kết luận định tính không đổi. | Bỏ, vì bảng đó dùng mốc cũ |  |
| *(nên thêm)* | XGBoost tự train mạnh hơn hẳn MLP trên Sparkov: FedAvg 300 vòng chỉ ngang nó ở α = 100 (+0,015) và thấp hơn ở α = 1 và 0,1 (−0,058 và −0,235, chưa có ý nghĩa thống kê sau hiệu chỉnh Holm; CI, p và p Holm ở bảng phụ lục `sparkov_gain`) | `fl_vs_local.csv` |

### Mục 8: Discussion

| Cũ | Mới | Nguồn |
|---|---|---|
| (ε = 8 còn 14–15/25 cặp, ε ≤ 1 còn 1/25 khi không tính chi phí) | (ε = 8 còn 12/25 cặp ở α = 1 và 7/25 ở α = 0,1; ε = 1 còn 1/25, khi không tính chi phí) | `e6_k0_by_eps.csv` |
| nhưng kết luận phụ thuộc vào dạng c(ε) do nhóm giả định | Thay bằng: Ở α = 0,1, kết luận này không phụ thuộc vào dạng c(ε) được giả định: với mọi ε hữu hạn, vòng lặp tham gia làm liên minh tan rã ngay cả khi k = 0 (trong ngân sách 300 vòng). Ở α = 1 thì vẫn phụ thuộc: khi k = 0 còn 9/25 ngân hàng (ε = 8) và 4/25 (ε = 4) | `e6_loop_summary.csv` |
| Ngân hàng nhỏ chịu nhiễu nặng nhất cũng chính là nhóm được lợi nhiều nhất từ FL (ít ca gian lận) | Bỏ. Được lợi nhiều hơn là ngân hàng ít *ca gian lận*, không phải ngân hàng ít *mẫu*: tương quan hạng giữa lợi ích và số mẫu là 0,00 (α = 1) và +0,36 (α = 0,1) | `e2_bank_gain.csv` |
| ngân hàng lớn tự train đã tốt đóng góp nhiều nhưng lợi ích gần 0 | ngân hàng tự train đã tốt, đóng góp nhiều nhưng lợi ích gần 0 | `e6_free_rider_groups.csv` |
| (0/3 ở α = 0,1 và 0/4 ở α = 1) | (0/5 ở α = 0,1 và 0/5 ở α = 1) | `e6_free_rider.csv` |
| mỗi nhóm có 3–5 cặp | mỗi nhóm có 5–6 cặp | `e6_free_rider_groups.csv` |
| Đóng góp và lợi ích nhận được còn ngược chiều ở α = 1 | Bỏ câu này (phần lớn do cách tính) | `e5_gain_correlation.csv` |

### Mục 9: Limitations

| Cũ | Mới | Nguồn |
|---|---|---|
| khoảng tin cậy rộng (±0,09 ở α = 1, ±0,15–0,25 ở α = 0,1), không đủ phân biệt mức chênh 0,03–0,05 | khoảng tin cậy rộng, nhất là ở α = 0,1 (±0,25 đến ±0,40 khi có DP) | `e3_v2_vs_local.csv` |
| trần 100 epoch cho MLP baseline (ULB: 30), nên mốc "tự train" giữa hai dataset không cùng ngân sách | Bỏ, cùng câu sau về 6/25 lần chạm trần. Thay bằng: quy tắc 100 epoch được chọn sau khi phát hiện bản dừng sớm bị hỏng | `LIMITATIONS.md` |
| (chuyển khoản theo Shapley trong E6 vẫn dùng số giả) | (E6 chưa có chuyển khoản theo Shapley) | code số giả đã xoá |
| còn E2 và E6 dùng MLP local dừng sớm; ở α = 0,1 hai mốc lệch trung bình 0,12 và thứ hạng ngược chiều | còn E2 và E6 dùng MLP tự train 100 epoch; hai mốc lệch trung bình 0,016; 0,032 và 0,016 (α = 100, 1 và 0,1) | `local_mlp_vs_e5.csv` |
| không mô phỏng việc rời đi | Bỏ, vì vòng lặp tham gia đã mô phỏng. Thay bằng: ngân hàng chỉ nhìn vòng hiện tại, đã rời thì không quay lại, và cả liên minh dùng chung một ε | `docs/E6_LOOP_REPORT.md` |
| mỗi nhóm chỉ có 3–5 cặp | mỗi nhóm chỉ có 5–6 cặp | `e6_free_rider_groups.csv` |

## 3. Lệch ở chữ số cuối do làm tròn hai lần

| Chỗ | Bản Word | Đúng (làm tròn từ số gốc) |
|---|---|---|
| E3, α = 1, chỉ cắt | 0,757 ± 0,022 | 0,756 ± 0,022 |
| E3, α = 1, không DP 300 vòng | 0,766 ± 0,013 | 0,766 ± 0,012 |
| E3, α = 0,1, không DP 300 vòng | 0,742 ± 0,036 | 0,741 ± 0,036 |
| E2, chọn μ, μ = 0,001 | test 0,697 | 0,696 |

Ba ô E3 lặp lại ở mục 7.6 (Bảng 8 và đoạn "Hai mốc FL"). Bảng trong `paper/tables/` đã dùng số đúng.

## 4. Không phải sửa

Mục 1, 5, 7.5 (E4), 8.1, 8.4 và 8.5: đã đối chiếu, không có số nào phụ thuộc mốc tự train. Ở mục 6.2, 6.3 và 6.4, các số AUPRC, FedProx − FedAvg, độ lệch client, σ và số lần sụp giữ nguyên.

## 5. Chỗ cần nhắc tới hình và bảng

Để thân bài còn dưới 12 trang, thân bài chỉ giữ hình và bảng chính, phần còn lại nằm ở phụ lục. Mỗi hình, bảng cần ít nhất một câu nhắc tới. Hình và bảng của E5, E6 đã có sẵn trong phần chữ.

| Mục | Sau cụm chữ này trong bản Word | Viết thêm | Ghi chú |
|---|---|---|---|
| 3.1 | α = 1 và α = 0,1 cho độ lệch nhãn tăng dần | `(Hình~\ref{fig:partition_share})` |  |
| 3.1 | Phép chia thay đổi nhiều theo hạt giống | `(Hình~\ref{fig:partition_label_min20} ở phụ lục là hạt giống 0)` |  |
| 3.1 | với pure có hạt giống mà tới 3 ngân hàng không có ca gian lận nào | `(Hình~\ref{fig:partition_share_pure} và~\ref{fig:partition_label_pure} ở phụ lục)` |  |
| 6.1 | FedAvg và mô hình tập trung không phân biệt được | `(Bảng~\ref{tab:e1_auprc}; Hình~\ref{fig:e1_auprc} ở phụ lục)` |  |
| 6.2 | FedProx với μ = 0,01 chọn trên AUPRC validation gộp | `(Bảng~\ref{tab:e2_mu} ở phụ lục)` |  |
| 6.2 | (1) FL có ích ở mọi mức non-IID | `(Bảng~\ref{tab:e2_gain} ở phụ lục)` | Đặt vào câu mới ở phần 2 |
| 6.2 | Khi α giảm, chất lượng FedAvg giảm | `(Hình~\ref{fig:e2_convergence} ở phụ lục)` |  |
| 6.3 | ngân hàng ít gian lận được lợi nhiều nhất | `(Hình~\ref{fig:e2_bank_gain})` |  |
| 6.4 | Ở α = 1, ε = 8, 4, 2 giữ được 0,72, 0,70, 0,68 | `(Bảng~\ref{tab:e3_dp}, Hình~\ref{fig:e3_eps_auprc})` |  |
| 6.4 | chưa chứng minh được FL có DP tốt hơn mỗi ngân hàng tự train | `(Bảng~\ref{tab:e3_xgb} ở phụ lục cho mốc XGBoost)` |  |
| 6.4 | Với cùng ε, ngân hàng nhỏ cần σ lớn gấp khoảng 5–11 lần ngân hàng lớn | `(Hình~\ref{fig:e3_sigma} ở phụ lục)` |  |
| 7.5 | AUC từ 0,498 đến 0,501 ở mọi mức | `(Bảng~\ref{tab:e4_mia} ở phụ lục)` |  |
| 7.5 | AUC trên mẫu gian lận là 0,54 (α = 1) và 0,57 (α = 0,1) | `(Hình~\ref{fig:e4_mia})` |  |
| 7.5 | Không có dòng nào trong 1 200 dòng DP vi phạm cận | `(Hình~\ref{fig:e4_roc_fraud} ở phụ lục)` |  |
| 7.5 | đi từ không DP sang ε = 8 mất 0,05 AUPRC | `(Hình~\ref{fig:e4_tradeoff} ở phụ lục)` |  |
| 7.6 | Bảng 7 cho AUPRC trên test toàn cục | `Bảng~\ref{tab:sparkov_auprc}` | Thay cho chữ "Bảng 7" |
| 7.6 | Hiệu FedAvg − MLP local (trung bình 5 ngân hàng | `(Bảng~\ref{tab:sparkov_gain} ở phụ lục)` |  |
| 7.6 | hiệu trung bình âm với CI dưới 0 ở mọi ε của cả hai α | `(Hình~\ref{fig:sparkov_eps_auprc}; Bảng~\ref{tab:sparkov_dp} ở phụ lục)` |  |
| 7.6 | không phát hiện được khác biệt có ý nghĩa thống kê; chi phí nhiễu | `(Hình~\ref{fig:sparkov_clip} ở phụ lục)` | Đặt ngay sau chữ "thống kê" |

## 6. Ghi chú nội bộ, không đưa vào bài

Bỏ cả mục 0 và mục 11. Trong phần chữ, không để tên thành viên, tên file, chữ "report" hay ngày chạy.

| Mục | Cụm chữ | Xử lý |
|---|---|---|
| 4 | Cấu hình được chọn trong lần chạy thử ngày 13/12 | Viết "trong một lần chạy thử trước đó", giữ phần còn lại |
| 6 | Quy ước chính thức (đã chốt với Vóc, 18/12) | Đưa nội dung vào mục Thiết lập, bỏ tên, ngày và câu về bản 13/12 |
| 6.1 | Cảnh báo khi viết bài. | Bỏ, ý này đã có ở mục Hạn chế (tinh chỉnh không đối xứng) |
| 6.4 | Số hiệu so với local lấy từ report E3 | Bỏ cả đoạn, bảng đã có hiệu và CI |
| 7.2 | Ghi chú cho 28/12 | Bỏ cùng cả mục 7.2 (danh sách bảng và hình) |
| 7.4.1 | Còn chờ Hùng: hình e6_free_rider | Bỏ, hình đã xong |
| 7.5 | Cách viết trong bài (theo khuyến nghị của Vóc) | Bỏ phần mở đầu, giữ kết luận và câu giải thích vì sao AUC ≈ 0,5 khi mô hình hỏng |
| 9 | Còn thiếu so với kế hoạch | Bỏ, đã có ở dòng "Hai bộ dữ liệu" |
