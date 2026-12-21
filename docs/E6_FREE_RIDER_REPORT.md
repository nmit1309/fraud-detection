# E6 (bổ sung): tình huống free-rider

Câu hỏi: ngân hàng nào **được lợi nhiều nhưng đóng góp ít** (free-rider), ngân hàng nào **đóng góp nhiều nhưng được lợi ít**, và hai nhóm này có còn muốn tham gia liên minh khi phải trả chi phí riêng tư không. Không train thêm: dùng lại kết quả E3 v2 và E5. Quy ước giống E1–E5 (test toàn cục cố định, seed 0–4, `min20`, mô hình vòng cuối).

### Tóm tắt cho Chóc
1. **Ở α = 0,1, free-rider là ngân hàng nhỏ, tự train yếu.** Mỗi seed có đúng một cặp như vậy (5 cặp): trung vị 2 641 mẫu train và 14 ca gian lận, MLP local 0,20 AUPRC, được lợi +0,54 nhưng đóng góp leave-one-out chỉ +0,011. Cả 5 cặp đều còn tham gia ở k = 0,05; 0,1 và 0,2 (dạng tuyến tính, chọn ε tốt nhất).
2. **Ngân hàng đóng góp nhiều nhưng được lợi ít** (3 cặp ở α = 0,1, 4 cặp ở α = 1) là ngân hàng lớn, tự train đã tốt (MLP local 0,74), lợi ích gần 0 (−0,003 và +0,039) và đóng góp cao nhất (+0,073 và +0,038). **Gần như không cặp nào còn tham gia** (0/3 và 0/4 ở k = 0,1; 1/4 ở α = 1, k = 0,05). Đây là chỗ liên minh có nguy cơ mất ổn định: ngân hàng mà liên minh cần nhất lại ít lý do ở lại.
3. **Phải đọc thận trọng.** Nhóm được chia theo lợi ích nên "lợi ích thấp thì không tham gia" một phần nằm sẵn trong cách chia. Mỗi nhóm chỉ có 3–5 cặp (ngân hàng, seed), và các cặp cùng seed không độc lập. Với 5 seed, chỉ mô tả, không phát hiện được kết luận có ý nghĩa thống kê.

## Thiết lập
- **Lợi ích:** `gain_global` không DP (FedAvg 100 vòng trừ MLP local, trên test toàn cục), `results/e3_v2_bank_gain.csv`, mode `off`. Chỉ có α ∈ {1; 0,1} vì E3 không chạy α = 100.
- **Đóng góp (chính):** leave-one-out v(N) − v(N∖{i}) từ `results/e5_coalitions.csv`. Dạng này đã loại phần "tự train" của ngân hàng i. Độ nhạy: Shapley (`contribution: shapley` trong `configs/e6.yaml`).
- **Nhóm:** trong từng (α, seed), so lợi ích và đóng góp với trung vị của 5 ngân hàng. `free_rider`: lợi ích cao hơn và đóng góp thấp hơn trung vị. `under_rewarded`: ngược lại. Còn lại là `other`.
- **Tham gia:** như E6 chính: U = gain_global(ε) − c(ε; k) > 0 với ε tốt nhất trong {0,5; 1; 2; 4; 8; ∞}; c(ε) có 3 dạng, `eps_cap` = 16, k ∈ {0; 0,02; 0,05; 0,1; 0,2; 0,4}.

## Kết quả

Đặc điểm từng nhóm (`results/e6_free_rider_groups.csv`, đóng góp = leave-one-out):

| α | nhóm | số cặp | lợi ích (không DP) | đóng góp | trung vị ca gian lận train | trung vị mẫu train | MLP local |
|---|---|---|---|---|---|---|---|
| 0,1 | free_rider | 5 | +0,540 | +0,011 | 14 | 2 641 | 0,201 |
| 0,1 | other | 17 | +0,126 | +0,041 | 15 | 20 941 | 0,615 |
| 0,1 | under_rewarded | 3 | −0,003 | +0,073 | 177 | 39 685 | 0,738 |
| 1 | free_rider | 4 | +0,139 | +0,001 | 28,5 | 21 480 | 0,643 |
| 1 | other | 17 | +0,118 | +0,007 | 45 | 30 387 | 0,665 |
| 1 | under_rewarded | 4 | +0,039 | +0,038 | 52 | 44 528 | 0,743 |

Số cặp còn tham gia khi chọn ε tốt nhất (`results/e6_free_rider.csv`), theo dạng chi phí tuyến tính / log / bão hòa:

| α | k | free_rider | other | under_rewarded |
|---|---|---|---|---|
| 0,1 | 0,05 | 5/5 · 5/5 · 5/5 | 11/17 · 11/17 · 11/17 | 0/3 · 0/3 · 0/3 |
| 0,1 | 0,1 | 5/5 · 5/5 · 5/5 | 8/17 · 8/17 · 8/17 | 0/3 · 0/3 · 0/3 |
| 0,1 | 0,2 | 5/5 · 5/5 · 4/5 | 5/17 · 4/17 · 3/17 | 0/3 · 0/3 · 0/3 |
| 1 | 0,05 | 4/4 · 4/4 · 4/4 | 9/17 · 9/17 · 9/17 | 1/4 · 1/4 · 1/4 |
| 1 | 0,1 | 3/4 · 2/4 · 2/4 | 5/17 · 4/17 · 4/17 | 0/4 · 0/4 · 0/4 |
| 1 | 0,2 | 3/4 · 1/4 · 0/4 | 4/17 · 1/17 · 1/17 | 0/4 · 0/4 · 0/4 |

- **Tương quan hạng** giữa lợi ích và đóng góp leave-one-out, trung bình qua seed: +0,10 (α = 0,1) và +0,06 (α = 1), tức gần như không có quan hệ.
- **Độ nhạy theo định nghĩa đóng góp.** Với Shapley, tương quan là +0,20 (α = 0,1) và **−0,42** (α = 1), nhóm có 3 / 19 / 3 và 6 / 12 / 7 cặp. Tương quan âm đó chủ yếu do Shapley đo năng lực tự train (xem `E5_E6_REPORT.md`): ngân hàng tự train mạnh thì Shapley cao nhưng lợi ích so với local thấp. Với leave-one-out thì nó gần như biến mất.
- **Khác biệt giữa các nhóm rõ ở α = 0,1** (free-rider nhỏ và yếu, under_rewarded lớn và mạnh), **mờ hơn ở α = 1**: ba nhóm có kích thước và MLP local gần nhau (0,64 / 0,67 / 0,74).

## Hạn chế
- Nhóm xác định bằng lợi ích, nên tỉ lệ tham gia theo nhóm một phần là hệ quả của cách chia.
- Mỗi nhóm có 3–5 cặp; đóng góp leave-one-out được đo trên test toàn cục chỉ có 95 ca gian lận nên có thể nằm trong nhiễu (có ô âm).
- Đóng góp và nhóm xác định khi **không DP** rồi giữ nguyên cho mọi ε; chưa đo đóng góp dưới DP.
- Đây không phải free-rider theo nghĩa chặt (dùng mô hình mà không góp dữ liệu): chưa chạy ngân hàng có dữ liệu nhưng không gửi cập nhật. Phép thử "người chơi vô dụng" nằm ở phụ lục E5.
- Chi phí c(ε), k và `eps_cap` là giả định mô hình (xem `LIMITATIONS.md`).

## Tái tạo
`python src/run_e6.py` (cần kết quả E5 trong `results/`). Ghi `results/e6_free_rider.csv`, `results/e6_free_rider_groups.csv` và hình `figures/e6_free_rider.*`. Đổi `free_rider.contribution` trong `configs/e6.yaml` giữa `loo` và `shapley` để lấy hai định nghĩa.
