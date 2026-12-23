# E6 (bổ sung): tình huống free-rider

Câu hỏi: ngân hàng nào **được lợi nhiều nhưng đóng góp ít** (free-rider), ngân hàng nào **đóng góp nhiều nhưng được lợi ít**, và hai nhóm này có còn muốn tham gia liên minh khi phải trả chi phí riêng tư không. Không train thêm: dùng lại kết quả E3 v2 và E5. Quy ước giống E1–E5 (test toàn cục cố định, seed 0–4, `min20`, mô hình vòng cuối).

> **Đổi mốc local (23/12/2026).** Lợi ích trước đây trừ MLP local **dừng sớm**. Bản đó có 5 ô sụp (AUPRC 0,001–0,015), và **3 trong 5 cặp free-rider ở α = 0,1 là ô sụp**. Mốc chính bây giờ là MLP local 100 epoch cố định, lấy epoch cuối. Đóng góp (E5), ε, k, 3 dạng chi phí, `eps_cap` = 16 và quy tắc chia nhóm theo trung vị giữ nguyên. Chạy lại với mốc cũ (`python src/run_e6.py --baseline earlystop`) cho đúng số cũ (lệch 0,0). Số cũ nằm ở `results/e6_free_rider*_earlystop.csv` và trong bảng [Trước/sau](#trướcsau-khi-đổi-mốc-local).

### Tóm tắt cho Chóc
1. **Phát hiện cũ "ở α = 0,1, free-rider là ngân hàng nhỏ, tự train yếu" biến mất khi đổi mốc.** Với mốc cũ, nhóm này có 5 cặp, trung vị 2 641 mẫu train, MLP local 0,20, lợi ích +0,54. Trong 5 cặp đó, 3 là ô MLP local sụp. Với mốc mới, nhóm có 6 cặp, trung vị **44 246,5** mẫu train (nhóm `other`: 7 076,5), MLP local 0,62 (nhóm `other`: 0,70), lợi ích +0,12 và đóng góp leave-one-out −0,022. Chỉ 3/5 cặp cũ còn là free-rider. Free-rider mới không nhỏ, chỉ tự train hơi kém hơn. Ở k = 0,1, chỉ 2/6 còn tham gia (cũ 5/5).
2. **Ngân hàng đóng góp nhiều nhưng được lợi ít (under_rewarded) vẫn không ở lại.** Có 5 cặp ở mỗi α (cũ 3 và 4). MLP local của nhóm cao nhất (0,74 và 0,76), lợi ích gần 0 (+0,003 và +0,024), đóng góp cao nhất (+0,092 và +0,034). 0/5 còn tham gia ở k = 0,1, ở cả 3 dạng chi phí và cả 2 mức α, và điều này đúng với mọi mốc local đã thử (0/2 đến 0/7 ở k = 0,1). **Nhưng lợi ích thấp đã nằm trong định nghĩa nhóm**: under_rewarded là các cặp có lợi ích không DP dưới trung vị của seed, nên khi chi phí riêng tư tăng, chúng rút lui trước. MLP local cao cũng vậy: trong một seed mọi ngân hàng nhận cùng một mô hình FL, nên lợi ích dưới trung vị đồng nghĩa với MLP local trên trung vị. Vì vậy "under_rewarded không ở lại" không phải phát hiện độc lập về động lực. Phần "ngân hàng lớn" thì không còn rõ: ở α = 0,1, trung vị mẫu train của nhóm (43 899) bằng của free-rider.
3. **Tương quan giữa lợi ích và đóng góp leave-one-out: chưa kết luận được, dấu đổi theo mốc.** Với mốc chính: −0,42 (α = 0,1) và −0,16 (α = 1); mốc cũ +0,10 và +0,06; qua 6 mốc local từ −0,66 đến +0,20 (`results/e6_baseline_sensitivity.csv`). Với Shapley, tương quan âm mạnh hơn (−0,40 và −0,86) nhưng phần lớn do cách tính (mục Kết quả), nên cũng không coi là bằng chứng về động lực.
4. **Phải đọc thận trọng.** Nhóm được chia theo lợi ích nên "lợi ích thấp thì không tham gia" một phần nằm sẵn trong cách chia. Mỗi nhóm chỉ có 5–6 cặp (ngân hàng, seed), và các cặp cùng seed không độc lập. Với 5 seed, đây chỉ là mô tả, không có kết luận nào có ý nghĩa thống kê.

## Thiết lập
- **Lợi ích:** `gain_global` không DP (FedAvg 100 vòng trừ MLP local 100 epoch, trên test toàn cục), `results/e3_v2_bank_gain.csv`, mode `off`. Chỉ có α ∈ {1; 0,1} vì E3 không chạy α = 100. `gain_own` (cùng định nghĩa trên test riêng của ngân hàng) chỉ để **mô tả**, vì test riêng rất nhiễu; nó không dùng để chia nhóm.
- **Đóng góp (chính):** leave-one-out v(N) − v(N∖{i}) từ `results/e5_coalitions.csv`. Dạng này đã loại phần "tự train" của ngân hàng i. Đóng góp không phụ thuộc mốc local. Độ nhạy: Shapley (`contribution: shapley` trong `configs/e6.yaml`).
- **Nhóm:** trong từng (α, seed), so lợi ích và đóng góp với trung vị của 5 ngân hàng. `free_rider`: lợi ích cao hơn và đóng góp thấp hơn trung vị. `under_rewarded`: ngược lại. Còn lại là `other`.
- **Tham gia:** như E6 chính: U = gain_global(ε) − c(ε; k) > 0 với ε tốt nhất trong {0,5; 1; 2; 4; 8; ∞}; c(ε) có 3 dạng, `eps_cap` = 16, k ∈ {0; 0,02; 0,05; 0,1; 0,2; 0,4}.

## Kết quả

Đặc điểm từng nhóm (`results/e6_free_rider_groups.csv`, đóng góp = leave-one-out, mốc MLP local 100 epoch):

| α | nhóm | số cặp | lợi ích (không DP) | `gain_own` (mô tả) | đóng góp | trung vị ca gian lận train | trung vị mẫu train | MLP local |
|---|---|---|---|---|---|---|---|---|
| 0,1 | free_rider | 6 | +0,124 | +0,069 (3/6 > 0) | −0,022 | 15 | 44 246,5 | 0,620 |
| 0,1 | other | 14 | +0,045 | −0,022 (7/14) | +0,047 | 15,5 | 7 076,5 | 0,695 |
| 0,1 | under_rewarded | 5 | +0,003 | +0,033 (3/5) | +0,092 | 15 | 43 899 | 0,738 |
| 1 | free_rider | 5 | +0,130 | +0,120 (5/5) | +0,003 | 31 | 24 047 | 0,658 |
| 1 | other | 15 | +0,059 | +0,106 (9/15) | +0,006 | 41 | 30 387 | 0,722 |
| 1 | under_rewarded | 5 | +0,024 | +0,089 (4/5) | +0,034 | 49 | 36 221 | 0,758 |

Số cặp còn tham gia khi chọn ε tốt nhất (`results/e6_free_rider.csv`), theo dạng chi phí tuyến tính / log / bão hòa:

| α | k | free_rider | other | under_rewarded |
|---|---|---|---|---|
| 0,1 | 0,05 | 6/6 · 6/6 · 6/6 | 5/14 · 5/14 · 5/14 | 0/5 · 0/5 · 0/5 |
| 0,1 | 0,1 | 2/6 · 2/6 · 2/6 | 2/14 · 2/14 · 2/14 | 0/5 · 0/5 · 0/5 |
| 0,1 | 0,2 | 2/6 · 2/6 · 1/6 | 2/14 · 1/14 · 1/14 | 0/5 · 0/5 · 0/5 |
| 1 | 0,05 | 5/5 · 5/5 · 5/5 | 6/15 · 6/15 · 6/15 | 1/5 · 1/5 · 1/5 |
| 1 | 0,1 | 3/5 · 3/5 · 3/5 | 3/15 · 2/15 · 2/15 | 0/5 · 0/5 · 0/5 |
| 1 | 0,2 | 1/5 · 1/5 · 0/5 | 2/15 · 1/15 · 0/15 | 0/5 · 0/5 · 0/5 |

- **Tương quan hạng** giữa lợi ích và đóng góp leave-one-out, trung bình qua seed: −0,42 (α = 0,1) và −0,16 (α = 1). Cũ là +0,10 và +0,06. **Chưa kết luận được, dấu đổi theo mốc** (bảng độ nhạy).
- **Độ nhạy theo định nghĩa đóng góp.** Với Shapley, tương quan là −0,40 (α = 0,1) và −0,86 (α = 1); nhóm free_rider / other / under_rewarded có 6 / 13 / 6 và 9 / 8 / 8 cặp. Cũ: +0,20 và −0,42; 3 / 19 / 3 và 6 / 12 / 7. Tương quan âm mạnh với Shapley **phần lớn do cách tính, không phải bằng chứng về động lực**: trong một seed mọi ngân hàng nhận cùng mô hình FL, nên lợi ích = AUPRC_FL − MLP local và ρ(Shapley, lợi ích) = −ρ(Shapley, MLP local) đúng tuyệt đối; Shapley chủ yếu là v({i})/5 (năng lực tự train, xem `E5_E6_REPORT.md`), và v({i}) tương quan với MLP local (+0,72 ở α = 1, +0,36 ở α = 0,1).
- **Khác biệt giữa các nhóm.** Với mốc mới, MLP local tăng dần từ free_rider qua other đến under_rewarded ở cả hai α (0,62 / 0,70 / 0,74 và 0,66 / 0,72 / 0,76). Thứ tự này là hệ quả của định nghĩa: nhóm chia theo lợi ích, và trong một seed lợi ích chỉ khác nhau ở MLP local. Khác biệt về kích thước và số ca gian lận ở α = 0,1 thì không còn: cả ba nhóm có trung vị 15 ca gian lận, và free_rider lẫn under_rewarded đều có trung vị khoảng 44 000 mẫu train.

## Trước/sau khi đổi mốc local

Theo nhóm (`results/e6_free_rider_groups_earlystop.csv` so với `results/e6_free_rider_groups.csv`):

| α | nhóm | số cặp cũ → mới | lợi ích cũ → mới | trung vị mẫu train cũ → mới | MLP local cũ → mới | tham gia ở k = 0,1 (tuyến tính) cũ → mới |
|---|---|---|---|---|---|---|
| 0,1 | free_rider | 5 → 6 | +0,540 → +0,124 | 2 641 → 44 246,5 | 0,201 → 0,620 | 5/5 → 2/6 |
| 0,1 | other | 17 → 14 | +0,126 → +0,045 | 20 941 → 7 076,5 | 0,615 → 0,695 | 8/17 → 2/14 |
| 0,1 | under_rewarded | 3 → 5 | −0,003 → +0,003 | 39 685 → 43 899 | 0,738 → 0,738 | 0/3 → 0/5 |
| 1 | free_rider | 4 → 5 | +0,139 → +0,130 | 21 480 → 24 047 | 0,643 → 0,658 | 3/4 → 3/5 |
| 1 | other | 17 → 15 | +0,118 → +0,059 | 30 387 → 30 387 | 0,665 → 0,722 | 5/17 → 3/15 |
| 1 | under_rewarded | 4 → 5 | +0,039 → +0,024 | 44 528 → 36 221 | 0,743 → 0,758 | 0/4 → 0/5 |

Theo từng cặp: `results/e6_free_rider_old_new.csv` (cột `collapsed_old` đánh dấu 5 ô từng sụp, cột `group_changed`). Nhóm cũ → mới: ở α = 0,1, 3/5 free_rider cũ vẫn là free_rider; ở α = 1 là 3/4. Tổng cộng 6/9. 5 ô từng sụp:

| α | seed | ngân hàng | MLP local cũ → mới | lợi ích cũ → mới | đóng góp | nhóm cũ → mới |
|---|---|---|---|---|---|---|
| 1 | 0 | 3 | 0,001 → 0,659 | +0,783 → +0,126 | +0,005 | other → other |
| 0,1 | 0 | 0 | 0,001 → 0,731 | +0,687 → −0,043 | +0,082 | **free_rider → other** |
| 0,1 | 0 | 1 | 0,015 → 0,728 | +0,673 → −0,040 | +0,410 | other → other |
| 0,1 | 1 | 0 | 0,001 → 0,693 | +0,725 → +0,033 | +0,009 | **free_rider → other** |
| 0,1 | 4 | 0 | 0,001 → 0,680 | +0,757 → +0,078 | −0,012 | free_rider → free_rider |

Câu kết luận phải đổi:
- "Ở α = 0,1, free-rider là ngân hàng nhỏ, tự train yếu … 5 cặp … đều còn tham gia ở k = 0,05; 0,1 và 0,2" → **không còn đúng**: free-rider mới không nhỏ (trung vị 44 246,5 mẫu), MLP local 0,62, chỉ 2/6 còn tham gia ở k = 0,1.
- "Ngân hàng đóng góp nhiều nhưng được lợi ít … là ngân hàng lớn, tự train đã tốt … gần như không cặp nào còn tham gia" → giữ phần "tự train tốt, lợi ích gần 0, không còn tham gia"; bỏ "lớn" ở α = 0,1.
- "Tương quan … +0,10 và +0,06, tức gần như không có quan hệ" → −0,42 và −0,16, và dấu phụ thuộc mốc local.
- "Khác biệt giữa các nhóm rõ ở α = 0,1 (free-rider nhỏ và yếu, under_rewarded lớn và mạnh)" → ở α = 0,1 chỉ còn khác biệt về MLP local (0,62 / 0,70 / 0,74), không còn khác biệt về kích thước hay số ca gian lận.

## Độ nhạy theo mốc local

`results/e6_baseline_sensitivity.csv` (xem thêm `E5_E6_REPORT.md`). Số cặp free_rider / other / under_rewarded, và số cặp mỗi nhóm còn tham gia ở k = 0,1 (tuyến tính):

| mốc local | α | nhóm (fr / other / ur) | free_rider còn tham gia | under_rewarded còn tham gia | ρ(lợi ích, đóng góp) |
|---|---|---|---|---|---|
| MLP 100 epoch (chính) | 0,1 | 6 / 14 / 5 | 2/6 | 0/5 | −0,42 |
| | 1 | 5 / 15 / 5 | 3/5 | 0/5 | −0,16 |
| MLP dừng sớm (cũ) | 0,1 | 5 / 17 / 3 | 5/5 | 0/3 | +0,10 |
| | 1 | 4 / 17 / 4 | 3/4 | 0/4 | +0,06 |
| MLP 300 epoch | 0,1 | 5 / 15 / 5 | 4/5 | 0/5 | −0,22 |
| | 1 | 4 / 17 / 4 | 2/4 | 0/4 | +0,02 |
| XGBoost local | 0,1 | 2 / 19 / 4 | 1/2 | 0/4 | +0,20 |
| | 1 | 6 / 15 / 4 | 2/6 | 0/4 | −0,28 |
| local chọn theo validation | 0,1 | 3 / 17 / 5 | 0/3 | 0/5 | +0,02 |
| | 1 | 5 / 16 / 4 | 2/5 | 0/4 | −0,16 |
| v({i}) của E5 | 0,1 | 6 / 12 / 7 | 3/6 | 0/7 | −0,66 |
| | 1 | 4 / 19 / 2 | 3/4 | 0/2 | +0,12 |

"Local chọn theo validation" (tên cũ "local tốt nhất"): mỗi ngân hàng chọn MLP local 100 epoch hoặc XGBoost local theo AUPRC val của chính nó; ở E1 mốc này kém XGBoost local ở α = 100 và α = 1 (0,775 so với 0,779; 0,743 so với 0,754), nên không phải mốc local mạnh nhất.

Giống nhau qua mọi mốc: under_rewarded không ở lại ở k = 0,1, và có MLP local cao nhất trong ba nhóm; cả hai điều này đã nằm trong định nghĩa nhóm (xem Tóm tắt mục 2). Không vững: kích thước nhóm, đặc điểm của free-rider, tỉ lệ free-rider còn tham gia (0/3 đến 5/5), và dấu của ρ.

## Hạn chế
- Nhóm xác định bằng lợi ích, nên tỉ lệ tham gia theo nhóm một phần là hệ quả của cách chia: lợi ích thấp (và, trong một seed, MLP local cao) nằm sẵn trong định nghĩa under_rewarded; lợi ích cao nằm sẵn trong định nghĩa free_rider.
- Mỗi nhóm có 5–6 cặp; đóng góp leave-one-out được đo trên test toàn cục chỉ có 95 ca gian lận, nên có thể nằm trong nhiễu (có ô âm).
- Lợi ích phụ thuộc mốc local (bảng độ nhạy). Quy tắc 100 epoch được chọn sau khi phát hiện lỗi dừng sớm (xem `LIMITATIONS.md`).
- `gain_own` đo trên test riêng có rất ít ca gian lận, nên chỉ để mô tả.
- Đóng góp và nhóm xác định khi **không DP** rồi giữ nguyên cho mọi ε; chưa đo đóng góp dưới DP.
- Đây không phải free-rider theo nghĩa chặt (dùng mô hình mà không góp dữ liệu): chưa chạy ngân hàng có dữ liệu nhưng không gửi cập nhật. Phép thử "người chơi vô dụng" nằm ở phụ lục E5.
- Chi phí c(ε), k và `eps_cap` là giả định mô hình (xem `LIMITATIONS.md`).

## Tái tạo
`python src/run_e6.py` (mốc chính; cần kết quả E5 trong `results/`) ghi `results/e6_free_rider.csv`, `results/e6_free_rider_groups.csv`, `results/e6_free_rider_pairs.csv` và hình `figures/e6_free_rider.*`. `python src/run_e6.py --baseline earlystop` (và ep300, xgb_local, local_best, e5_single) ghi cùng các file có hậu tố `_{mốc}`. `python scripts/e6_baseline_compare.py` ghi `results/e6_free_rider_old_new.csv` và `results/e6_baseline_sensitivity.csv`. Đổi `free_rider.contribution` trong `configs/e6.yaml` giữa `loo` và `shapley` để lấy hai định nghĩa đóng góp.
