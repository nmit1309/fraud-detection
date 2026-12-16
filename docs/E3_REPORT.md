# E3: FedAvg với DP-SGD mức mẫu (Opacus)

## Phiên bản

- **E3 v1** (toàn bộ số liệu bên dưới): tinh chỉnh ở ε = 4, một seed (99), 100 vòng cố định. Kết quả: `results/e3_v1_*.csv`, `figures/e3_v1_*`, checkpoint `checkpoints/e3_v1/` (độ nhạy: `checkpoints/e3_v1/sens/`). Giữ nguyên, không xoá.
- **E3 v2** (đang làm): tinh chỉnh lại có quy tắc, vì v1 **chưa hội tụ ở vòng 100**. Điều này xác định từ đường AUPRC theo vòng ([figures/e3_v1_by_round.pdf](../figures/e3_v1_by_round.pdf)), không phải từ việc nhìn kết quả test. v2 chọn (số vòng ∈ {100, 300}, lr ∈ {1e-3, 3e-3, 1e-2}, C ∈ {1, 3}) tại ε = 2, α = 1, theo val gộp ở vòng cuối, trung bình qua 3 seed tinh chỉnh {97, 98, 99}; config `configs/e3.yaml`, kết quả `results/e3_v2_*`. Khi v2 xong, số liệu v1 ở đây chuyển thành phụ lục. Cấu hình chọn được: 300 vòng, C = 3, lr = 1e-3, batch 512, δ = 1e-6. **C = 3 ở v2 được chọn theo quy tắc tinh chỉnh định trước trên seed tách riêng (97–99), khác với v1, nơi C = 3 chỉ là phụ lục độ nhạy** (ở v1 nó chỉ tốt hơn trên test, nên không được dùng).

## E3 v1

Tái tạo: `python src/run_e3.py --config configs/e3_v1.yaml --parts tune select check --jobs 12`, rồi `python src/run_e3.py --config configs/e3_v1.yaml --parts main sens --jobs 12`, rồi `python src/report_e3.py --config configs/e3_v1.yaml` (in mọi bảng dưới đây, và vẽ thêm AUPRC theo vòng); kiểm tra phụ về δ: `python scripts/delta_probe.py`. Quy ước giống E1/E2: test toàn cục cố định (`split_seed=2026`), seed 0–4, `min20`, 100 vòng, mô hình ở **vòng cuối**, AUPRC trên test toàn cục. DP mức mẫu, Poisson sampling, accountant RDP cộng dồn qua mọi vòng; ε toàn hệ = max_i ε_i (parallel composition), δ = 1e-6.

### Tóm tắt cho Chóc

DP tốn rất nhiều AUPRC trong bài toán này, và tốn nhiều hơn khi dữ liệu càng lệch giữa các ngân hàng. Ở α = 1, ε = 8 và ε = 4 vẫn giữ được 0,68 và 0,66 (so với 0,78 khi không có DP); ε = 2 còn 0,60, nhưng từ ε = 1 trở xuống mô hình gần như không học được gì (0,19 ở ε = 1, sụp hẳn ở ε = 0,5). Ở α = 0,1 sự sụt giảm đến sớm hơn nhiều: 0,52 ở ε = 8, 0,28 ở ε = 4, và 4/5 seed sụp ở ε = 2. So với MLP chỉ train cục bộ, FedAvg + DP chỉ ngang bằng ở α = 1 với ε = 8 (+0,005, CI 95% −0,07 đến +0,08) và không ở mức ε nào thắng có ý nghĩa thống kê; ở α = 0,1 thì không ở mức ε nào bằng được MLP local. Cách giải thích hợp lý nhất là mất cân bằng lớp: với C = 1, gần như mọi gradient của mẫu gian lận bị cắt, một batch 512 trung bình chỉ có chưa tới 1 mẫu gian lận nên tín hiệu gian lận chỉ cỡ C, trong khi nhiễu là σC; thêm vào đó, ngân hàng nhỏ cần σ lớn gấp 5–10 lần ngân hàng lớn để có cùng ε. Phần lớn các lần chạy DP vẫn còn đang tăng ở vòng 100 sau một pha dài AUPRC ≈ 0, nên "sụp" ở đây nghĩa là chưa thoát khỏi pha đó trong 100 vòng, không phải phân kỳ. Clip-only (không nhiễu) chỉ làm mất 0,007–0,025 AUPRC, nên gần như toàn bộ chi phí đến từ nhiễu.

### Cấu hình (bước 1, tinh chỉnh)

Chọn trên **val gộp ở vòng cuối**, ε = 4, α = 1, `min20`, **seed 99** (tách khỏi seed đánh giá), δ = 1e-5, lưới C ∈ {1, 3, 10, 30, 100} × lr ∈ {1e-3, 3e-3} × batch ∈ {512, 2048}. Cả 20 ô nằm trong `results/e3_v1_tuning.csv`, kể cả batch 2048.

- **Batch 2048 bị loại vì không khả thi, không phải vì kết quả.** Ở α = 0,1 nhiều ngân hàng có n_i < 2048 (976, 1097, 1149, …), nên q = 2048/n_i > 1. Ràng buộc này biết trước từ kích thước dữ liệu. Quy tắc chọn vẫn là val tốt nhất ở ε = 4, chỉ trong tập khả thi (batch 512).
- **Cấu hình chính: C = 1, lr = 1e-3, batch = 512** (val 0,8292). Ô thắng tuyệt đối là C = 3, batch 2048 (val 0,8311).
- **Kết quả ε = 1 KHÔNG được dùng để chọn.** Lần chạy ε = 1 (seed 99) chỉ để kiểm tra không sụp: C = 1 cho 0,63, C = 3 cho 0,67. Độ nhạy theo C ở phụ lục.
- lr = 1e-3 và batch = 512 trùng E1, nên mốc `off` chính là FedAvg E1 (run_id không đổi, chạy lại lệch 0,0 so với `e1_runs.csv`); không cần mốc `off` riêng.
- Lưới chính dùng δ = 1e-6 thay vì 1e-5, vì ở α = 0,1 có ngân hàng n_i = 147 873 > 1/1e-5. Ảnh hưởng của việc này: xem mục "Lệch giữa tinh chỉnh và lưới chính".

### Phần 1: off, clip-only, ε = 8, 4

AUPRC test toàn cục, AUPRC của ngân hàng tệ nhất (trên test riêng của ngân hàng), recall ở ngưỡng chọn trên val; mean ± std qua 5 seed.

| α | Mode | AUPRC toàn cục | AUPRC ngân hàng tệ nhất | Recall | Số lần sụp |
|---|---|---|---|---|---|
| 1 | off | 0,7823 ± 0,0203 | 0,6569 ± 0,1211 | 0,7389 ± 0,0455 | 0/5 |
| 1 | clip-only | 0,7749 ± 0,0233 | 0,6226 ± 0,1092 | 0,7537 ± 0,0362 | 0/5 |
| 1 | ε = 8 | 0,6788 ± 0,0209 | 0,4112 ± 0,1320 | 0,7263 ± 0,0349 | 0/5 |
| 1 | ε = 4 | 0,6571 ± 0,0247 | 0,4363 ± 0,1580 | 0,7411 ± 0,0160 | 0/5 |
| 0,1 | off | 0,7408 ± 0,0341 | 0,4353 ± 0,1807 | 0,6989 ± 0,0768 | 0/5 |
| 0,1 | clip-only | 0,7162 ± 0,0609 | 0,3992 ± 0,1846 | 0,6568 ± 0,0728 | 0/5 |
| 0,1 | ε = 8 | 0,5231 ± 0,1657 | 0,1764 ± 0,2118 | 0,5642 ± 0,1829 | 0/5 |
| 0,1 | ε = 4 | 0,2767 ± 0,2664 | 0,1003 ± 0,2234 | 0,3095 ± 0,2863 | 0/5 |

### Phần 2: ε = 2, 1, 0,5

| α | ε | AUPRC toàn cục | AUPRC ngân hàng tệ nhất | Recall | Số lần sụp |
|---|---|---|---|---|---|
| 1 | 2 | 0,5962 ± 0,0529 | 0,3434 ± 0,1915 | 0,6737 ± 0,0774 | 0/5 |
| 1 | 1 | 0,1871 ± 0,1676 | 0,0992 ± 0,1471 | 0,1642 ± 0,1159 | 0/5 |
| 1 | 0,5 | 0,0010 ± 0,0001 | 0,0005 ± 0,0002 | 0,8000 ± 0,4472 | 5/5 |
| 0,1 | 2 | 0,1226 ± 0,2712 | 0,1113 ± 0,2485 | 0,5326 ± 0,5001 | 4/5 |
| 0,1 | 1 | 0,0051 ± 0,0094 | 0,0004 ± 0,0006 | 0,6063 ± 0,5252 | 4/5 |
| 0,1 | 0,5 | 0,0009 ± 0,0000 | 0,0002 ± 0,0001 | 0,7958 ± 0,4449 | 5/5 |

**Sụp** = AUPRC ≤ 2 × tỉ lệ gian lận của test toàn cục (2 × 0,00167 = 0,00335). Các lần chạy sụp **vẫn được tính** vào trung bình; tổng cộng 18/70 (`results/e3_v1_collapse.csv`). Recall cao ở các ô sụp (0,6–0,8) là giả: ngưỡng chọn trên val rơi xuống mức gắn nhãn gian lận cho gần như mọi giao dịch, nên không nên đọc cột recall ở những ô này. Nhiều lần chạy sụp có AUPRC ≈ 0,0009, **thấp hơn** tỉ lệ gian lận, tức thứ tự điểm số còn ngược nhẹ so với ngẫu nhiên.

Tham chiếu (cùng test toàn cục, `min20`): MLP local 0,6738 ± 0,0661 (α = 1) và 0,5473 ± 0,0877 (α = 0,1); MLP tập trung (dừng sớm) 0,7947; XGBoost tập trung 0,8469.

Hình: [figures/e3_v1_eps_auprc.pdf](../figures/e3_v1_eps_auprc.pdf) (hình 1, AUPRC toàn cục theo ε), [figures/e3_v1_eps_worst_bank.pdf](../figures/e3_v1_eps_worst_bank.pdf) (hình 2, ngân hàng tệ nhất), [figures/e3_v1_sigma_vs_n.pdf](../figures/e3_v1_sigma_vs_n.pdf) (hình 3, σ_i theo n_i).

### ε nhỏ nhất mà FedAvg + DP vẫn hơn MLP local

Hiệu cặp theo seed (FedAvg + DP − trung bình MLP local của 5 ngân hàng trong cùng seed), CI 95% theo t với 4 bậc tự do (`results/e3_v1_vs_local.csv`):

| α | ε | Hiệu | CI 95% | Số seed thắng |
|---|---|---|---|---|
| 1 | off | +0,109 | [+0,018; +0,200] | 5/5 |
| 1 | clip-only | +0,101 | [+0,012; +0,191] | 5/5 |
| 1 | 8 | +0,005 | [−0,068; +0,079] | 1/5 |
| 1 | 4 | −0,017 | [−0,081; +0,048] | 1/5 |
| 1 | 2 | −0,078 | [−0,168; +0,013] | 1/5 |
| 0,1 | off | +0,194 | [+0,112; +0,275] | 5/5 |
| 0,1 | clip-only | +0,169 | [+0,098; +0,240] | 5/5 |
| 0,1 | 8 | −0,024 | [−0,135; +0,086] | 3/5 |
| 0,1 | 4 | −0,271 | [−0,508; −0,033] | 1/5 |

- **α = 1:** ε nhỏ nhất có hiệu trung bình dương là **ε = 8**, nhưng CI chứa 0 và chỉ 1/5 seed thắng. Không có ε hữu hạn nào mà FedAvg + DP hơn MLP local một cách có ý nghĩa.
- **α = 0,1:** không có ε nào hữu hạn mà hiệu trung bình dương. Ở ε = 8 hai bên ngang nhau trong nhiễu; từ ε = 4 trở xuống FedAvg + DP kém hơn rõ.

Lưu ý: MLP local không có DP. So sánh này hỏi "tham gia FL có DP có còn đáng hơn tự train không", chứ không so hai mô hình cùng mức riêng tư.

### Ngân hàng nhỏ cần σ lớn hơn nhiều

Với cùng ε, σ_i tăng gần như theo n_i^(−1/2) trên thang log–log (hình 3). Ở ε = 4: α = 1 có σ từ 1,19 (n = 89 212) đến 5,68 (n = 2 855); α = 0,1 có σ từ 1,00 (n = 147 873) đến 9,51 (n = 976). Ngân hàng nhỏ gửi lên bản cập nhật nhiễu hơn nhiều, nhưng vì FedAvg cân theo n_i nên ảnh hưởng của chúng lên mô hình chung cũng nhỏ. Hệ quả cho phần động lực tham gia: ngân hàng nhỏ chịu cùng ε nhưng nhận mô hình kém hơn trên dữ liệu của chính mình (hình 2), nên lợi ích tham gia của họ giảm nhanh nhất khi ε giảm.

### Tỉ lệ gradient bị cắt (C = 1)

Tỉ lệ gradient từng mẫu có chuẩn > C, gộp 5 ngân hàng trong một lần chạy, mean ± std qua seed (`results/e3_v1_clip_summary.csv`):

| α | Mode | Gian lận, vòng 1 | Hợp lệ, vòng 1 | Gian lận, vòng 100 | Hợp lệ, vòng 100 |
|---|---|---|---|---|---|
| 1 | clip-only | 0,981 ± 0,017 | 0,121 ± 0,079 | 0,264 ± 0,022 | 0,0001 |
| 1 | ε = 8 | 0,977 ± 0,021 | 0,123 ± 0,081 | 0,828 ± 0,169 | 0,0002 |
| 1 | ε = 4 | 0,976 ± 0,023 | 0,126 ± 0,082 | 1,000 ± 0,000 | 0,0002 |
| 1 | ε = 2 | 0,973 ± 0,020 | 0,135 ± 0,086 | 1,000 ± 0,000 | 0,0001 |
| 1 | ε = 1 | 0,967 ± 0,022 | 0,153 ± 0,093 | 1,000 ± 0,000 | 0,0000 |
| 1 | ε = 0,5 | 0,964 ± 0,021 | 0,177 ± 0,098 | 1,000 ± 0,000 | 0,0000 |
| 0,1 | clip-only | 0,961 ± 0,029 | 0,080 ± 0,039 | 0,356 ± 0,089 | 0,0000 |
| 0,1 | ε = 8 | 0,958 ± 0,029 | 0,081 ± 0,040 | 0,886 ± 0,256 | 0,0001 |
| 0,1 | ε = 4 | 0,955 ± 0,028 | 0,083 ± 0,041 | 0,989 ± 0,025 | 0,0001 |
| 0,1 | ε = 2 | 0,951 ± 0,029 | 0,088 ± 0,044 | 1,000 ± 0,000 | 0,0000 |
| 0,1 | ε = 1 | 0,946 ± 0,028 | 0,099 ± 0,050 | 1,000 ± 0,000 | 0,0000 |
| 0,1 | ε = 0,5 | 0,944 ± 0,028 | 0,117 ± 0,060 | 1,000 ± 0,000 | 0,0000 |

Ở vòng đầu, gần như mọi mẫu gian lận bị cắt. Khi không có nhiễu (clip-only), mô hình học được gian lận và tỉ lệ này giảm còn 26–36 %. Có nhiễu thì đến vòng 100 mẫu gian lận vẫn bị cắt 83–100 %. Cách giải thích hợp lý nhất (chưa kiểm chứng riêng) là mô hình chưa học được lớp gian lận, nên gradient của các mẫu này vẫn lớn. Mẫu hợp lệ thì gần như không bị cắt. Nói cách khác, cắt gradient cân bằng lại hai lớp theo hướng bất lợi cho lớp hiếm: mỗi mẫu gian lận chỉ đóng góp tối đa C, giống một mẫu hợp lệ bị phân loại sai.

### Diễn biến theo vòng: các lần chạy DP chưa hội tụ ở vòng 100

AUPRC test trung bình qua 5 seed tại một số vòng (`results/e3_v1_history.csv`, hình [figures/e3_v1_by_round.pdf](../figures/e3_v1_by_round.pdf); chỉ để mô tả, không dùng để chọn):

| α | ε | Vòng 25 | Vòng 50 | Vòng 75 | Vòng 90 | Vòng 100 |
|---|---|---|---|---|---|---|
| 1 | 8 | 0,320 | 0,639 | 0,673 | 0,680 | 0,679 |
| 1 | 4 | 0,044 | 0,558 | 0,640 | 0,661 | 0,657 |
| 1 | 2 | 0,001 | 0,109 | 0,437 | 0,578 | 0,596 |
| 1 | 1 | 0,001 | 0,001 | 0,013 | 0,085 | 0,187 |
| 0,1 | 8 | 0,047 | 0,179 | 0,440 | 0,463 | 0,523 |
| 0,1 | 4 | 0,001 | 0,109 | 0,166 | 0,235 | 0,277 |
| 0,1 | 2 | 0,001 | 0,002 | 0,075 | 0,117 | 0,123 |

Các lần chạy DP đi qua một pha dài AUPRC ≈ 0,001 (thứ tự gần như ngẫu nhiên hoặc ngược) rồi mới tăng; pha này dài hơn khi ε nhỏ hơn. Ở ε = 1 (α = 1) và ε ≤ 4 (α = 0,1), AUPRC vẫn đang tăng ở vòng 100. Không có lần chạy nào cho thấy học được rồi phân kỳ. Như vậy, 18 lần "sụp" là chưa thoát khỏi pha đầu, chứ không phải lỗi số học. Lưu ý quan trọng: **tăng số vòng ở cùng ε không miễn phí**, vì accountant cộng dồn qua mọi vòng nên σ phải tăng theo. Số vòng = 100 được giữ cố định từ E1 và chưa được tinh chỉnh cho DP.

### Lệch giữa tinh chỉnh và lưới chính

Ở ε = 1, α = 1, C = 1, lần kiểm tra lúc tinh chỉnh (seed 99, δ = 1e-5) đạt 0,628, nhưng lưới chính (seed 0–4, δ = 1e-6) chỉ đạt 0,187 ± 0,168. Lệch lớn như vậy nên tôi chạy thêm ba lần kiểm tra để tách hai khác biệt (seed và δ). Ba lần này **không** thuộc kết quả chính và không dùng để chọn gì (`results/e3_v1_delta_probe.csv`):

| Seed | δ = 1e-6 (lưới chính) | δ = 1e-5 |
|---|---|---|
| 0 | 0,377 | 0,517 (kiểm tra) |
| 3 | 0,007 | 0,048 (kiểm tra) |
| 99 | 0,610 (kiểm tra) | 0,628 (tinh chỉnh) |

- **Seed là khác biệt chính.** Seed 99 vẫn đạt 0,61 ở δ = 1e-6, còn seed 3 vẫn gần sụp ở δ = 1e-5. Phép chia của seed 99 có một ngân hàng 84 928 mẫu (σ = 3,63), nên nhiễu tổng hợp nhỏ hơn.
- **δ cũng có ảnh hưởng.** Đổi δ làm σ đổi khoảng 10 %, nhưng ε = 1 nằm ngay trên vách dốc của đường ε–AUPRC, nên thay đổi nhỏ này đủ làm seed 0 lệch 0,14.
- Hệ quả: lần kiểm tra ε = 1 trên seed 99 lạc quan hơn nhiều so với lưới chính. Nó chỉ đúng vai trò "không sụp trên một seed", và không nên đọc như ước lượng hiệu năng ở ε = 1.

### Vì sao không thêm `pos_weight` (quyết định thiết kế)

Loss giữ như E1: `BCEWithLogitsLoss()` không có `pos_weight`. Với DP-SGD, gradient của từng mẫu bị cắt về chuẩn ≤ C **sau khi** đã nhân trọng số. Nhân loss của mẫu gian lận với w chỉ nhân chuẩn gradient của nó với w, còn hướng thì không đổi. Vì vậy với một mẫu gian lận đã có chuẩn > C, gradient sau khi cắt vẫn là C theo đúng hướng đó, bất kể w bằng bao nhiêu: trọng số không có tác dụng. Nó chỉ tác động lên những mẫu gian lận *chưa* bị cắt, và trong E3 v1 đó là phần rất nhỏ (bảng tỉ lệ bị cắt ở trên):

- vòng 1: 94–98 % mẫu gian lận bị cắt, ở mọi ε và cả clip-only, tức `pos_weight` chỉ có thể ảnh hưởng 2–6 % mẫu gian lận;
- vòng 100, có nhiễu: 83–100 % (ε = 8), 99–100 % (ε ≤ 4).

Ngoại lệ là clip-only ở vòng cuối (chỉ 26–36 % bị cắt), nhưng đó là mốc không nhiễu, nơi mô hình đã học được lớp gian lận. Thêm `pos_weight` còn làm mốc off không còn là FedAvg E1. Muốn tăng tín hiệu gian lận dưới DP thì phải đổi cách cắt hoặc cách lấy mẫu (ví dụ ngưỡng cắt riêng theo lớp), không phải đổi trọng số loss; E3 không làm việc này.

### Kiểm tra hợp lý: AUPRC theo ε

`results/e3_v1_monotonic_check.csv`, hiệu cặp theo seed giữa hai mức ε liền nhau, kiểm định t cặp.

- **AUPRC toàn cục:** giảm ở **mọi** bước khi ε giảm, cả hai α (off → clip-only → 8 → 4 → 2 → 1 → 0,5). Không có chỗ tăng.
- **AUPRC ngân hàng tệ nhất:** có **2 chỗ tăng** khi ε giảm:
  - α = 1, ε 8 → 4: +0,025 ± 0,042, 2/5 seed tăng, p = 0,25;
  - α = 0,1, ε 4 → 2: +0,011 ± 0,025, 1/5 seed tăng, p = 0,38.

  Cả hai đều nhỏ hơn độ lệch chuẩn của hiệu theo seed, p > 0,05, nên nằm trong nhiễu giữa các seed. Ngân hàng tệ nhất được đánh giá trên test riêng có rất ít ca gian lận, nên AUPRC của nó vốn nhiễu (std 0,13–0,22). Tôi không tìm thêm giải thích cho hai chỗ này.

### Phụ lục: độ nhạy theo C (không phải cấu hình chính)

Cùng lr = 1e-3, batch = 512, α = 1, seed 0–4, δ = 1e-6, chỉ đổi C = 1 → C = 3 (`results/e3_v1_sens_*.csv`, hình [figures/e3_v1_sens_clip.pdf](../figures/e3_v1_sens_clip.pdf)). **Đây là phân tích độ nhạy; C = 3 không được dùng ở đâu trong kết quả chính.**

| ε | C = 1 (chính) | C = 3 | C3 − C1 (cặp) | Số seed C = 3 thắng |
|---|---|---|---|---|
| 8 | 0,6788 ± 0,0209 | 0,6969 ± 0,0174 | +0,018 ± 0,018 | 5/5 |
| 4 | 0,6571 ± 0,0247 | 0,6828 ± 0,0160 | +0,026 ± 0,024 | 4/5 |
| 2 | 0,5962 ± 0,0529 | 0,6358 ± 0,0503 | +0,040 ± 0,009 | 5/5 |
| 1 | 0,1871 ± 0,1676 | 0,2463 ± 0,1869 | +0,059 ± 0,078 | 4/5 |
| 0,5 | 0,0010 ± 0,0001 | 0,0010 ± 0,0001 | 0,000 | – |

C = 3 tốt hơn C = 1 một chút ở mọi ε có học được (+0,02 đến +0,06). Trên seed 99 (val, ε = 4) thứ tự ngược lại (0,829 so với 0,822), tức tinh chỉnh trên một seed không đủ để phân biệt hai giá trị này. Kết luận chính không đổi: C = 3 cũng không hơn MLP local ở ε nào (ε = 8: 0,697 so với 0,674, chỉ +0,02, chưa kiểm định), và cũng sụp ở ε = 0,5.

### Hạn chế (cũng ghi trong LIMITATIONS.md)

- Tinh chỉnh C, lr, batch dùng dữ liệu riêng tư, nằm ngoài ngân sách ε; dùng seed 99 tách khỏi seed đánh giá.
- Batch 2048 bị loại vì không khả thi ở α = 0,1, biết trước từ kích thước dữ liệu; kết quả ε = 1 không dùng để chọn.
- RDP là cận trên; accountant PRV cho ε thấp hơn khoảng 7–8 %.
- Nhiễu sinh từ bộ sinh có seed (`secure_mode=False`) để tái tạo được; không dùng cho triển khai thật.
- Số vòng (100) không tinh chỉnh cho DP; nhiều lần chạy DP chưa hội tụ ở vòng 100.
- Loss không có `pos_weight` (giữ như E1). Dưới cắt gradient theo từng mẫu, trọng số gần như không có tác dụng (mục "Vì sao không thêm `pos_weight`").
- MLP local dùng để so sánh không có DP.
