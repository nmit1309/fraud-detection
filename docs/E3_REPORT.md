# E3: FedAvg với DP-SGD mức mẫu (Opacus)

## Phiên bản

- **E3 v2 (bản chính, mục đầu tiên bên dưới)** và **E3 v1 (phụ lục, mục cuối)**.
- **E3 v1**: tinh chỉnh ở ε = 4, một seed (99), 100 vòng cố định. Kết quả: `results/e3_v1_*.csv`, `figures/e3_v1_*`, checkpoint `checkpoints/e3_v1/` (độ nhạy: `checkpoints/e3_v1/sens/`). Giữ nguyên, không xoá.
- **E3 v2** (xong 16/12/2026, đủ 80 lần chạy): tinh chỉnh lại có quy tắc, vì v1 **chưa hội tụ ở vòng 100**. Chẩn đoán này dựa trên đường AUPRC theo vòng của v1. **Hình dùng lúc quyết định ([figures/e3_v1_by_round.pdf](../figures/e3_v1_by_round.pdf)) vẽ AUPRC test toàn cục, không phải val**, nên quyết định làm lại đã được đưa ra khi nhìn đường test. Đường val gộp của mọi ô (α, ε), vẽ thêm sau ([figures/e3_v1_by_round_val.pdf](../figures/e3_v1_by_round_val.pdf), `results/e3_v1_val_test_by_round.csv`), có cùng hình dạng: đứng ≈ 0,001 nhiều vòng, rồi tăng, và vẫn còn tăng ở vòng 100 (vd. α = 1, ε = 2: val vòng 60/80/100 = 0,27/0,51/0,59, test = 0,24/0,50/0,60). Vì vậy dùng val cũng dẫn tới cùng chẩn đoán "chưa hội tụ". v2 chọn (số vòng ∈ {100, 300}, lr ∈ {1e-3, 3e-3, 1e-2}, C ∈ {1, 3}) tại ε = 2, α = 1, theo val gộp ở vòng cuối, trung bình qua 3 seed tinh chỉnh {97, 98, 99}; config `configs/e3.yaml`, kết quả `results/e3_v2_*`, hình `figures/e3_v2_*`, checkpoint `checkpoints/e3_v2/`. Số liệu v1 nay là phụ lục. Cấu hình chọn được: 300 vòng, C = 3, lr = 1e-3, batch 512, δ = 1e-6. **C = 3 ở v2 được chọn theo quy tắc tinh chỉnh định trước trên seed tách riêng (97–99), khác với v1, nơi C = 3 chỉ là phụ lục độ nhạy** (ở v1 nó chỉ tốt hơn trên test, nên không được dùng).

## E3 v2 (bản chính)

Cách tái tạo: chạy `python src/run_e3.py --parts tune --jobs 12`, rồi `python src/run_e3.py --parts off main --jobs 12`, rồi `python src/report_e3.py`. Script cuối in mọi bảng v2 dưới đây và vẽ hình 1–4. Bảng v1 cạnh v2 lấy từ `python src/report_e3.py --config configs/e3_v1.yaml` rồi `python scripts/e3_compare_v1_v2.py` (kết quả ở `results/e3_v1_v2_compare.csv`). Quy ước giống E1/E2:
- test toàn cục cố định (`split_seed=2026`), seed 0–4, `min20`;
- mô hình ở **vòng cuối**, AUPRC trên test toàn cục;
- DP mức mẫu, Poisson sampling, accountant RDP cộng dồn qua mọi vòng;
- ε toàn hệ = max_i ε_i;
- **δ = 1e-6 cho mọi lần chạy DP**, cả tinh chỉnh lẫn lưới chính.

### Tóm tắt cho Chóc

1. Sau khi tinh chỉnh lại (300 vòng, C = 3, lr = 1e-3, chọn trên val của các seed tinh chỉnh 97–99, không nhìn test), DP tốn ít AUPRC hơn hẳn v1. Ở α = 1, ε = 8, 4, 2 giữ được 0,72, 0,70, 0,68 (v1: 0,68, 0,66, 0,60), so với 0,77 khi không có DP với cùng 300 vòng.
2. ε = 1 nay học được (0,54 ± 0,13; v1 chỉ đạt 0,19), còn ε = 0,5 vẫn gần như hỏng (0,09, 2/5 seed sụp).
3. Ở α = 0,1, tức dữ liệu rất lệch giữa các ngân hàng, DP vẫn đắt và bất ổn: 0,59 ở ε = 8 và 0,51 ở ε = 4, với độ lệch giữa các seed rất lớn (0,19–0,27). Từ ε = 2 trở xuống mô hình gần như không dùng được.
4. So với MLP local 100 epoch (mốc chính từ 23/12/2026), **không có ε hữu hạn nào mà FedAvg + DP hơn tự train**. Ở α = 1 chỉ ε = 8 có hiệu trung bình dương (+0,002 [−0,016; +0,021], 12/25 cặp được lợi). ε = 4 là −0,015 [−0,032; +0,002]. ε = 2 kém có ý nghĩa (−0,034 [−0,056; −0,012], p Holm 0,025), nhưng với mốc 300 epoch thì chưa có ý nghĩa (−0,022, p Holm 0,080), nên theo quy ước chỉ viết "không hơn". ε ≤ 1 kém có ý nghĩa với cả hai mốc. Ở α = 0,1 mọi ε hữu hạn có hiệu trung bình âm. Theo cách đếm của E2, ở ε hữu hạn có nhiều nhất 12/25 cặp (α = 1) và 7/25 (α = 0,1) được lợi, so với 20–21/25 khi không có DP. So với XGBoost local, ở α = 1, ε = 2 kém có ý nghĩa cả sau Holm (−0,071, p Holm 0,028); ε = 4 chỉ có ý nghĩa theo p gốc (−0,052, p 0,037; p Holm 0,073). Với mốc cũ (dừng sớm, có 5 ô sụp), hiệu trung bình dương từ ε = 2 (α = 1) và ε = 8 (α = 0,1); nhận định đó không còn đúng. Nói thẳng: chưa chứng minh được FL có DP tốt hơn tự train.
5. Trên val tinh chỉnh, phần lớn cải thiện đến từ việc tăng số vòng (100 → 300), không phải từ C. v1 dừng ở vòng 100 trong khi các lần chạy DP còn đang tăng. Ở v2, α = 1, ε = 8 và 4 đã đi ngang ở vòng 300, nhưng ε ≤ 2 và mọi ε ở α = 0,1 vẫn còn tăng, nên số của các ô này là cận dưới của mức có thể đạt nếu train lâu hơn với cùng σ, mà việc đó lại tốn thêm ε.
6. Clip-only (cắt gradient, không nhiễu) chỉ mất 0,01–0,02 so với không DP, nên chi phí gần như hoàn toàn đến từ nhiễu. Với cùng ε, ngân hàng nhỏ phải dùng σ lớn gấp 5–11 lần ngân hàng lớn.
7. Khi so v1 với v2, cần nhớ v2 là lần tinh chỉnh thứ hai, tức một bậc tự do của nhà nghiên cứu (ghi trong LIMITATIONS.md). Mốc không DP công bằng cho v2 là off 300 vòng.

### Tinh chỉnh (bước 1)

Lưới gồm số vòng ∈ {100, 300} × lr ∈ {1e-3, 3e-3, 1e-2} × C ∈ {1, 3}, batch 512, tại ε = 2, α = 1, `min20`, δ = 1e-6. Mỗi ô chạy 3 seed tinh chỉnh {97, 98, 99}. Các seed này tách khỏi seed đánh giá 0–4: phép chia Dirichlet và khởi tạo đều khác. σ được tính lại theo số vòng để giữ đúng ε. Quy tắc chọn được định trước khi chạy: chọn ô có AUPRC val gộp ở vòng cuối, trung bình qua 3 seed, cao nhất; nếu hoà thì lấy ô có số vòng, C, lr nhỏ hơn. Test toàn cục không dùng để chọn; cột test trong `results/e3_v2_tuning_summary.csv` chỉ để tham khảo.

| Vòng | C | lr | Val vòng cuối (mean ± std, 3 seed) | Chọn |
|---|---|---|---|---|
| 300 | 3 | 1e-3 | 0,754 ± 0,056 | ✔ |
| 300 | 1 | 1e-3 | 0,740 ± 0,045 | |
| 100 | 3 | 3e-3 | 0,726 ± 0,069 | |
| 300 | 1 | 3e-3 | 0,725 ± 0,080 | |
| 100 | 1 | 3e-3 | 0,718 ± 0,079 | |
| 300 | 3 | 3e-3 | 0,717 ± 0,085 | |
| 100 | 3 | 1e-3 | 0,676 ± 0,095 | |
| 100 | 1 | 1e-3 (cấu hình v1) | 0,612 ± 0,209 | |
| 100 / 300 | 1 / 3 | 1e-2 | 0,370–0,553 | |

- **Cấu hình chính: 300 vòng, C = 3, lr = 1e-3, batch 512.**
- Ô thứ hai (300 vòng, C = 1) chỉ kém 0,014, ít hơn std qua seed, nên lựa chọn giữa C = 1 và C = 3 không chắc chắn. Khác biệt lớn là giữa 300 vòng và 100 vòng ở lr = 1e-3: 0,61 → 0,74 với C = 1.
- **C = 3 ở v2 được chọn theo quy tắc tinh chỉnh định trước, trên các seed tách riêng (97–99).** Điều này khác v1: ở đó C = 3 chỉ là phụ lục độ nhạy, vì nó chỉ tốt hơn trên test nên không được dùng.
- Hình val theo vòng: [figures/e3_v2_tuning_by_round.pdf](../figures/e3_v2_tuning_by_round.pdf).

### Kết quả chính: v2 đặt cạnh v1

Bảng dưới cho AUPRC test toàn cục và AUPRC của ngân hàng tệ nhất (trên test riêng của ngân hàng), mean ± std qua 5 seed, kèm số lần sụp. Lưới v2 có đủ 80 lần chạy, trong đó 12 lần sụp; v1 có 70 lần chạy, 18 lần sụp. Có hai mốc không DP:
- **off (300 vòng)**: cùng số vòng và lr với cấu hình DP v2. Đây là mốc so sánh công bằng cho v2.
- **off (E1, 100 vòng)**: FedAvg E1. Chạy lại thì trùng `e1_runs.csv` ở cả 10 lần, lệch tối đa 0,0.

Off và clip-only không có đảm bảo DP (ε = ∞), nên không ghi δ.

| α | Mode | v1: AUPRC toàn cục | v2: AUPRC toàn cục | v1: ngân hàng tệ nhất | v2: ngân hàng tệ nhất | v1: sụp | v2: sụp |
|---|---|---|---|---|---|---|---|
| 1 | off (300 vòng) | – | 0,7656 ± 0,0125 | – | 0,6094 ± 0,0807 | – | 0/5 |
| 1 | off (E1, 100 vòng) | 0,7823 ± 0,0203 | 0,7823 ± 0,0203 | 0,6569 ± 0,1211 | 0,6569 ± 0,1211 | 0/5 | 0/5 |
| 1 | clip-only | 0,7749 ± 0,0233 | 0,7565 ± 0,0218 | 0,6226 ± 0,1092 | 0,5817 ± 0,1434 | 0/5 | 0/5 |
| 1 | ε = 8 | 0,6788 ± 0,0209 | 0,7188 ± 0,0123 | 0,4112 ± 0,1320 | 0,4821 ± 0,0897 | 0/5 | 0/5 |
| 1 | ε = 4 | 0,6571 ± 0,0247 | 0,7014 ± 0,0143 | 0,4363 ± 0,1580 | 0,4577 ± 0,0834 | 0/5 | 0/5 |
| 1 | ε = 2 | 0,5962 ± 0,0529 | 0,6825 ± 0,0119 | 0,3434 ± 0,1915 | 0,3982 ± 0,1502 | 0/5 | 0/5 |
| 1 | ε = 1 | 0,1871 ± 0,1676 | 0,5354 ± 0,1301 | 0,0992 ± 0,1471 | 0,2897 ± 0,2103 | 0/5 | 0/5 |
| 1 | ε = 0,5 | 0,0010 ± 0,0001 | 0,0922 ± 0,1830 | 0,0005 ± 0,0002 | 0,0788 ± 0,1631 | 5/5 | 2/5 |
| 0,1 | off (300 vòng) | – | 0,7415 ± 0,0363 | – | 0,3828 ± 0,1597 | – | 0/5 |
| 0,1 | off (E1, 100 vòng) | 0,7408 ± 0,0341 | 0,7408 ± 0,0341 | 0,4353 ± 0,1807 | 0,4353 ± 0,1807 | 0/5 | 0/5 |
| 0,1 | clip-only | 0,7162 ± 0,0609 | 0,7220 ± 0,0430 | 0,3992 ± 0,1846 | 0,2943 ± 0,1027 | 0/5 | 0/5 |
| 0,1 | ε = 8 | 0,5231 ± 0,1657 | 0,5942 ± 0,1884 | 0,1764 ± 0,2118 | 0,1980 ± 0,1584 | 0/5 | 0/5 |
| 0,1 | ε = 4 | 0,2767 ± 0,2664 | 0,5149 ± 0,2657 | 0,1003 ± 0,2234 | 0,1331 ± 0,1085 | 0/5 | 0/5 |
| 0,1 | ε = 2 | 0,1226 ± 0,2712 | 0,2172 ± 0,3047 | 0,1113 ± 0,2485 | 0,0558 ± 0,1242 | 4/5 | 1/5 |
| 0,1 | ε = 1 | 0,0051 ± 0,0094 | 0,1180 ± 0,2618 | 0,0004 ± 0,0006 | 0,1113 ± 0,2485 | 4/5 | 4/5 |
| 0,1 | ε = 0,5 | 0,0009 ± 0,0000 | 0,0009 ± 0,0001 | 0,0002 ± 0,0001 | 0,0002 ± 0,0001 | 5/5 | 5/5 |

Chú thích bảng:
- v1 dùng C = 1, 100 vòng, lr = 1e-3. v2 dùng C = 3, 300 vòng, lr = 1e-3.
- δ = 1e-6 ở mọi dòng DP của cả hai bản. Off và clip-only không có đảm bảo DP (ε = ∞), nên không ghi δ: cột `delta` để trống; `eps_actual_max` = inf ở clip-only và trống ở off.
- **Sụp** = AUPRC ≤ 2 × tỉ lệ gian lận của test toàn cục (0,00335). Lần chạy sụp vẫn được tính vào trung bình (`results/e3_v2_collapse.csv`).
- ε thực tế (RDP, max qua ngân hàng) luôn ≤ mục tiêu, và kém mục tiêu nhiều nhất 0,002.
- Tham chiếu (cùng test, `min20`, α = 1 / α = 0,1): MLP local 100 epoch 0,7164 ± 0,0204 / 0,6853 ± 0,0289; XGBoost local 0,7539 ± 0,0350 / 0,6673 ± 0,0861; local chọn theo validation 0,7431 ± 0,0300 / 0,7153 ± 0,0484 (kém XGBoost local ở α = 1); MLP local 300 epoch 0,7045 / 0,6525. MLP tập trung (dừng sớm) 0,7947; XGBoost tập trung 0,8469.

Nhận xét:
- Ở mọi ô DP còn học được, v2 cao hơn v1: +0,04 (ε = 8) đến +0,35 (ε = 1) ở α = 1. Độ lệch giữa các seed ở α = 1, ε ≥ 2 cũng giảm mạnh (std 0,012–0,014 so với 0,02–0,05).
- Ở α = 0,1, mức tăng lớn ở ε = 4 (+0,24), nhưng std vẫn khoảng 0,27, tức kết quả phụ thuộc nhiều vào phép chia.
- Off 300 vòng thấp hơn off E1 ở α = 1 (0,766 so với 0,782). Không có DP, AUPRC đạt đỉnh quanh vòng 50 rồi giảm nhẹ (hình 4), nên train lâu hơn mà không có nhiễu là hơi quá. Vì vậy chi phí DP của v2 nên đo so với off 300 vòng.
- Ngân hàng tệ nhất ở α = 0,1 kém đi ở clip-only và ε = 2 so với v1, trong khi AUPRC toàn cục tăng. Chỉ số này nhiễu (std 0,10–0,25), và tôi không tìm thêm giải thích.

Các hình:
- [figures/e3_v2_eps_auprc.pdf](../figures/e3_v2_eps_auprc.pdf) (hình 1): AUPRC toàn cục theo ε, trục log. Clip-only và off nằm ở mép phải: kim cương đặc là off E1, kim cương rỗng là off 300 vòng. Có đường ngang cho MLP local 100 epoch (theo α), MLP tập trung và XGBoost tập trung. XGBoost local và local chọn theo validation không vẽ; số ở bảng mục dưới.
- [figures/e3_v2_eps_worst_bank.pdf](../figures/e3_v2_eps_worst_bank.pdf) (hình 2): AUPRC ngân hàng tệ nhất theo ε.
- [figures/e3_v2_sigma_vs_n.pdf](../figures/e3_v2_sigma_vs_n.pdf) (hình 3): σ_i theo n_i.
- [figures/e3_v2_by_round.pdf](../figures/e3_v2_by_round.pdf) (hình 4): AUPRC theo vòng ở các mức ε. Ô trái là α = 1; ô phải (α = 0,1) để đối chiếu.

### ε nhỏ nhất mà FedAvg + DP vẫn hơn mốc local

**Mốc và cách tính, giống E2.**
- Mốc chính: **MLP local 100 epoch cố định, lấy epoch cuối** (`results/e1_local_ep100_runs.csv`; từ 23/12/2026, xem `docs/E2_REPORT.md` và `LIMITATIONS.md`). Đối chiếu: XGBoost local; local chọn theo validation (mỗi ngân hàng chọn MLP 100 epoch hoặc XGBoost theo AUPRC val của chính nó; kém XGBoost local ở α = 1); MLP local 300 epoch (độ nhạy cho FL 300 vòng); MLP local dừng sớm (mốc cũ, phụ lục: `results/e3_v2_vs_local_earlystop.csv`). AUPRC đo trên **test toàn cục**.
- Hiệu cặp theo seed: AUPRC FL − trung bình mốc của 5 ngân hàng cùng seed; CI 95 % theo t (4 bậc tự do); p của kiểm định t cặp; p Holm qua 2 mức α trong cùng (mốc, mode). E2 (`results/fl_vs_local.csv`) hiệu chỉnh qua 3 mức α, nên cùng một hiệu (off E1) có thể có p Holm khác nhau giữa hai bảng.
- `gain_global` theo từng (ngân hàng, seed) như E2: AUPRC FL − AUPRC mốc của chính ngân hàng đó, cả hai trên test toàn cục; báo số cặp > 0 trên 25, giá trị nhỏ nhất, trung vị (`results/e3_v2_bank_gain*.csv`). Trung bình 25 giá trị `gain_global` **bằng đúng** cột "Hiệu", vì mỗi seed có 5 ngân hàng với trọng số như nhau (`report_e3.vs_local` kiểm tra điều này).
- Mốc không phải ngân hàng mạnh nhất trong seed: mốc là trung bình 5 ngân hàng (cột "Hiệu") hoặc từng ngân hàng (`gain_global`).
- Dòng off (E1) trùng E2: +0,066 và 21/25 ở α = 1; +0,056 và 20/25 ở α = 0,1.
- Không tính CI t trên 25 cặp, vì 5 ngân hàng cùng seed dùng chung một mô hình FL nên các cặp không độc lập; CI như vậy sẽ hẹp giả.

Mốc chính, MLP local 100 epoch (`results/e3_v2_vs_local.csv`):

| α | Mode | Hiệu (cặp theo seed) | CI 95 % (t, 4 bậc tự do) | p | p Holm | Số seed thắng | `gain_global` > 0 (cặp) | `gain_global` nhỏ nhất / trung vị |
|---|---|---|---|---|---|---|---|---|
| 1 | off (300 vòng) | +0,049 | [+0,029; +0,070] | 0,003 | 0,005 | 5/5 | 20/25 | −0,049 / +0,034 |
| 1 | off (E1) | +0,066 | [+0,034; +0,098] | 0,005 | 0,009 | 5/5 | 21/25 | −0,032 / +0,045 |
| 1 | clip-only | +0,040 | [+0,031; +0,049] | 0,0003 | 0,0005 | 5/5 | 18/25 | −0,049 / +0,035 |
| 1 | 8 | +0,002 | [−0,016; +0,021] | 0,73 | 0,75 | 3/5 | 12/25 | −0,087 / −0,010 |
| 1 | 4 | −0,015 | [−0,032; +0,002] | 0,072 | 0,14 | 1/5 | 10/25 | −0,104 / −0,028 |
| 1 | 2 | −0,034 | [−0,056; −0,012] | 0,013 | 0,025 | 0/5 | 6/25 | −0,110 / −0,033 |
| 1 | 1 | −0,181 | [−0,328; −0,035] | 0,026 | 0,026 | 0/5 | 1/25 | −0,399 / −0,156 |
| 1 | 0,5 | −0,624 | [−0,849; −0,399] | 0,002 | 0,002 | 0/5 | 0/25 | −0,787 / −0,702 |
| 0,1 | off (300 vòng) | +0,056 | [−0,011; +0,123] | 0,081 | 0,081 | 5/5 | 20/25 | −0,093 / +0,034 |
| 0,1 | off (E1) | +0,056 | [−0,011; +0,122] | 0,081 | 0,081 | 4/5 | 20/25 | −0,052 / +0,033 |
| 0,1 | clip-only | +0,037 | [−0,040; +0,114] | 0,25 | 0,25 | 3/5 | 14/25 | −0,119 / +0,017 |
| 0,1 | 8 | −0,091 | [−0,344; +0,161] | 0,37 | 0,75 | 1/5 | 7/25 | −0,472 / −0,041 |
| 0,1 | 4 | −0,171 | [−0,519; +0,178] | 0,25 | 0,25 | 1/5 | 5/25 | −0,684 / −0,099 |
| 0,1 | 2 | −0,468 | [−0,867; −0,069] | 0,031 | 0,031 | 1/5 | 3/25 | −0,771 / −0,635 |
| 0,1 | 1 | −0,567 | [−0,922; −0,212] | 0,011 | 0,023 | 0/5 | 1/25 | −0,777 / −0,691 |
| 0,1 | 0,5 | −0,684 | [−0,720; −0,649] | < 0,0001 | < 0,0001 | 0/5 | 0/25 | −0,777 / −0,693 |

Các mốc đối chiếu: hiệu [CI 95 %], p Holm, số cặp có `gain_global` > 0 (`results/e3_v2_vs_local_xgb_local.csv`, `_local_best.csv`, `_ep300.csv`):

| α | Mode | − XGBoost local | − local chọn theo validation | − MLP local 300 epoch |
|---|---|---|---|---|
| 1 | off (300 vòng) | +0,012 [−0,031; +0,055]; 0,49; 10/25 | +0,023 [−0,011; +0,056]; 0,26; 10/25 | +0,061 [+0,037; +0,085]; 0,004; 21/25 |
| 1 | off (E1) | +0,028 [−0,029; +0,086]; 0,24; 13/25 | +0,039 [−0,008; +0,086]; 0,16; 13/25 | +0,078 [+0,040; +0,116]; 0,009; 22/25 |
| 1 | clip-only | +0,003 [−0,036; +0,041]; 0,86; 8/25 | +0,013 [−0,008; +0,035]; 0,31; 9/25 | +0,052 [+0,029; +0,075]; 0,006; 20/25 |
| 1 | 8 | −0,035 [−0,083; +0,013]; 0,22; 5/25 | −0,024 [−0,060; +0,011]; 0,26; 6/25 | +0,014 [−0,010; +0,038]; 0,34; 13/25 |
| 1 | 4 | −0,052 [−0,100; −0,005]; 0,073; 4/25 | −0,042 [−0,076; −0,008]; 0,053; 6/25 | −0,003 [−0,029; +0,023]; 0,75; 9/25 |
| 1 | 2 | −0,071 [−0,119; −0,024]; 0,028; 4/25 | −0,061 [−0,097; −0,024]; 0,020; 6/25 | −0,022 [−0,048; +0,004]; 0,080; 7/25 |
| 1 | 1 | −0,219 [−0,383; −0,054]; 0,021; 1/25 | −0,208 [−0,359; −0,057]; 0,019; 1/25 | −0,169 [−0,321; −0,017]; 0,037; 2/25 |
| 0,1 | off (300 vòng) | +0,074 [−0,012; +0,161]; 0,15; 15/25 | +0,026 [−0,052; +0,105]; 0,41; 15/25 | +0,089 [+0,025; +0,153]; 0,018; 21/25 |
| 0,1 | off (E1) | +0,074 [+0,004; +0,143]; 0,086; 14/25 | +0,026 [−0,047; +0,098]; 0,38; 14/25 | +0,088 [+0,017; +0,159]; 0,026; 23/25 |
| 0,1 | clip-only | +0,055 [−0,030; +0,140]; 0,30; 11/25 | +0,007 [−0,067; +0,081]; 0,81; 10/25 | +0,070 [+0,001; +0,138]; 0,047; 18/25 |
| 0,1 | 8 | −0,073 [−0,235; +0,088]; 0,28; 7/25 | −0,121 [−0,360; +0,117]; 0,26; 5/25 | −0,058 [−0,323; +0,206]; 0,57; 9/25 |
| 0,1 | 4 | −0,152 [−0,406; +0,101]; 0,17; 5/25 | −0,201 [−0,533; +0,132]; 0,17; 4/25 | −0,138 [−0,498; +0,223]; 0,70; 7/25 |
| 0,1 | 2 | −0,450 [−0,799; −0,101]; 0,028; 2/25 | −0,498 [−0,895; −0,102]; 0,025; 2/25 | −0,435 [−0,839; −0,032]; 0,080; 4/25 |

ε = 1 ở α = 0,1 và ε = 0,5 ở cả hai α kém mọi mốc, CI dưới 0.

- **α = 1:** ε nhỏ nhất có hiệu trung bình dương so với mốc chính là **ε = 8**, nhưng chỉ +0,002, 3/5 seed và 12/25 ngân hàng được lợi, tức là hoà. Ở ε = 4, trung vị `gain_global` đã âm (−0,028): quá nửa số ngân hàng tự train tốt hơn. ε = 2 kém MLP local 100 epoch có ý nghĩa (p Holm 0,025), nhưng với MLP 300 epoch thì chưa (p Holm 0,080). Theo quy ước, hai bản khác nhau thì dùng kết luận yếu hơn: "FedAvg + DP ở ε = 2 không hơn MLP local". Với XGBoost local và local chọn theo validation, ε = 2 kém có ý nghĩa sau Holm (p Holm 0,028 và 0,020).
- **α = 0,1:** không có ε hữu hạn nào có hiệu trung bình dương với bất kỳ mốc nào. Ngân hàng thiệt nhiều nhất ở ε = 8 mất 0,47. Từ ε = 2 trở xuống, FedAvg + DP kém hơn rõ (CI dưới 0 với mốc chính).
- **Không có ε hữu hạn nào mà FedAvg + DP hơn mốc local một cách có ý nghĩa (CI > 0), ở cả hai α và với mọi mốc đã thử.** Theo cách đếm của E2, ở ε hữu hạn có nhiều nhất 12/25 (α = 1) và 7/25 (α = 0,1) ngân hàng được lợi so với mốc chính; không có DP là 20–21/25. Ngay cả không DP, FedAvg 300 vòng cũng không hơn XGBoost local hay local chọn theo validation một cách có ý nghĩa.
- **Đổi mốc đổi kết luận.** Với mốc cũ (dừng sớm), ε nhỏ nhất có hiệu dương là ε = 2 (α = 1) và ε = 8 (α = 0,1), và không DP có 20–24/25 cặp được lợi (`results/e3_v2_vs_local_earlystop.csv`). Phần lớn chênh lệch đến từ 5 ô MLP local sụp của bản cũ.
- Với 5 seed, CI ở α = 1, ε ≥ 2 hẹp (khoảng ±0,02 với mốc chính), đủ để thấy ε ≤ 2 không hơn tự train. Ở α = 0,1, CI rất rộng (±0,25–0,40) vì FedAvg + DP rất bất ổn theo seed.
- Lưu ý: các mốc local không có DP. Câu hỏi ở đây là tham gia FL có DP có còn đáng hơn tự train hay không.

### Ngân hàng nhỏ cần σ lớn hơn nhiều

Với cùng ε, σ_i tăng gần như theo n_i^(−1/2) (hình 3). Vì accountant cộng dồn qua 300 vòng, σ của v2 lớn hơn v1 ở cùng ε:

| α | ε | σ ngân hàng lớn nhất (n_i) | σ ngân hàng nhỏ nhất (n_i) |
|---|---|---|---|
| 1 | 8 | 1,13 (89 212) | 5,33 (2 855) |
| 1 | 4 | 1,81 | 9,73 |
| 1 | 2 | 3,22 | 18,2 |
| 1 | 1 | 6,02 | 34,7 |
| 1 | 0,5 | 11,6 | 66,3 |
| 0,1 | 8 | 0,96 (147 873) | 8,92 (976) |
| 0,1 | 4 | 1,47 | 16,4 |
| 0,1 | 2 | 2,54 | 30,8 |
| 0,1 | 1 | 4,69 | 58,8 |
| 0,1 | 0,5 | 8,91 | 112,5 |

(Bảng lấy các ngân hàng có n_i lớn nhất và nhỏ nhất trên mọi seed, từ `results/e3_v2_per_bank.csv`.) Dù σ lớn hơn, v2 vẫn tốt hơn v1, vì nhiễu trên mỗi vòng được bù bằng nhiều vòng hơn và C lớn hơn. Ngân hàng nhỏ gửi lên bản cập nhật nhiễu hơn nhiều; FedAvg cân theo n_i nên ảnh hưởng của họ lên mô hình chung nhỏ. Hệ quả là ngân hàng tệ nhất mất nhiều nhất: từ off 300 vòng đến ε = 4, AUPRC của nó giảm từ 0,61 xuống 0,46 (α = 1) và từ 0,38 xuống 0,13 (α = 0,1).

### Tỉ lệ gradient bị cắt (C = 3)

Bảng cho tỉ lệ gradient từng mẫu có chuẩn > C, gộp 5 ngân hàng trong một lần chạy, mean ± std qua 5 seed (`results/e3_v2_clip_summary.csv`). Vòng cuối là vòng 300.

| α | Mode | Gian lận, vòng 1 | Hợp lệ, vòng 1 | Gian lận, vòng 300 | Hợp lệ, vòng 300 |
|---|---|---|---|---|---|
| 1 | clip-only | 0,822 ± 0,047 | 0,0004 | 0,176 ± 0,027 | 0,0000 |
| 1 | ε = 8 | 0,735 ± 0,063 | 0,0007 | 0,411 ± 0,115 | 0,0002 |
| 1 | ε = 4 | 0,707 ± 0,069 | 0,0008 | 0,524 ± 0,178 | 0,0002 |
| 1 | ε = 2 | 0,673 ± 0,081 | 0,0011 | 0,794 ± 0,228 | 0,0002 |
| 1 | ε = 1 | 0,617 ± 0,071 | 0,0015 | 1,000 ± 0,000 | 0,0001 |
| 1 | ε = 0,5 | 0,577 ± 0,064 | 0,0020 | 1,000 ± 0,000 | 0,0000 |
| 0,1 | clip-only | 0,649 ± 0,148 | 0,0003 | 0,320 ± 0,129 | 0,0000 |
| 0,1 | ε = 8 | 0,597 ± 0,143 | 0,0005 | 0,866 ± 0,276 | 0,0001 |
| 0,1 | ε = 4 | 0,581 ± 0,137 | 0,0007 | 0,890 ± 0,246 | 0,0001 |
| 0,1 | ε = 2 | 0,564 ± 0,124 | 0,0009 | 0,936 ± 0,143 | 0,0000 |
| 0,1 | ε = 1 | 0,544 ± 0,114 | 0,0012 | 1,000 ± 0,000 | 0,0000 |
| 0,1 | ε = 0,5 | 0,527 ± 0,111 | 0,0015 | 1,000 ± 0,000 | 0,0000 |

- Với C = 3, ở vòng đầu có 53–82 % mẫu gian lận bị cắt (v1 với C = 1: 94–98 %). Mẫu hợp lệ gần như không bị cắt (≤ 0,2 %).
- Ở vòng cuối, tỉ lệ cắt mẫu gian lận đi theo mức học được. Khi mô hình đã học được lớp gian lận (clip-only, ε = 8 ở α = 1), gradient của chúng nhỏ lại và ít bị cắt hơn (18–41 %). Ở ε ≤ 1, tỉ lệ này là 100 %.
- Ở vòng 1, khi ε giảm, tỉ lệ cắt mẫu gian lận **giảm** còn tỉ lệ cắt mẫu hợp lệ tăng. Vòng 1 đã gồm nhiều bước SGD cục bộ có nhiễu, nên trong vòng này mô hình đã khác nhau giữa các mức ε. Cách giải thích hợp lý nhất (chưa kiểm chứng riêng) là nhiễu lớn hơn làm mô hình bớt lệch về lớp hợp lệ.
- **Hệ quả cho quyết định không dùng `pos_weight`:** lập luận ở v1 dựa trên việc 94–100 % mẫu gian lận bị cắt. Ở C = 3, vòng 1 còn 18–47 % mẫu gian lận chưa bị cắt, và với các mẫu này `pos_weight` có tác dụng. Lập luận vì thế yếu hơn ở v2. Quyết định vẫn giữ (không thêm `pos_weight`, để mốc off vẫn là FedAvg E1 và tránh thêm một chiều tinh chỉnh), và điều này được ghi trong LIMITATIONS.md.

### Diễn biến theo vòng

Bảng cho AUPRC test trung bình qua 5 seed tại một số vòng (`results/e3_v2_history.csv`, hình 4). Bảng chỉ để mô tả, không dùng để chọn.

| α | Mode | Vòng 50 | Vòng 100 | Vòng 150 | Vòng 200 | Vòng 250 | Vòng 300 |
|---|---|---|---|---|---|---|---|
| 1 | off (300 vòng) | 0,798 | 0,782 | 0,776 | 0,776 | 0,770 | 0,766 |
| 1 | clip-only | 0,790 | 0,785 | 0,773 | 0,764 | 0,762 | 0,756 |
| 1 | ε = 8 | 0,606 | 0,686 | 0,703 | 0,714 | 0,720 | 0,719 |
| 1 | ε = 4 | 0,247 | 0,654 | 0,679 | 0,687 | 0,698 | 0,701 |
| 1 | ε = 2 | 0,001 | 0,360 | 0,598 | 0,646 | 0,673 | 0,683 |
| 1 | ε = 1 | 0,001 | 0,001 | 0,077 | 0,403 | 0,541 | 0,535 |
| 1 | ε = 0,5 | 0,001 | 0,001 | 0,001 | 0,002 | 0,037 | 0,092 |
| 0,1 | off (300 vòng) | 0,751 | 0,741 | 0,745 | 0,741 | 0,742 | 0,741 |
| 0,1 | clip-only | 0,735 | 0,729 | 0,736 | 0,735 | 0,733 | 0,722 |
| 0,1 | ε = 8 | 0,124 | 0,357 | 0,496 | 0,598 | 0,612 | 0,594 |
| 0,1 | ε = 4 | 0,009 | 0,136 | 0,212 | 0,327 | 0,512 | 0,515 |
| 0,1 | ε = 2 | 0,001 | 0,049 | 0,119 | 0,136 | 0,160 | 0,217 |
| 0,1 | ε = 1 | 0,001 | 0,001 | 0,001 | 0,051 | 0,110 | 0,118 |
| 0,1 | ε = 0,5 | 0,001 | 0,001 | 0,001 | 0,001 | 0,001 | 0,001 |

- Pha đầu với AUPRC ≈ 0,001 vẫn còn, nhưng ở α = 1, mọi ε ≥ 1 đã thoát pha này trước vòng 300.
- Không có DP thì AUPRC đạt đỉnh sớm (vòng 30–50) rồi giảm chậm.

**Đã đi ngang chưa (vòng 250 so với vòng 300).** Bảng dưới lấy từ `results/e3_v2_plateau.csv`, `report_e3.plateau`, cùng dữ liệu với hình 4. Vì AUPRC từng vòng khá nhiễu, phán định dùng trung bình trượt 10 vòng (vòng 241–250 so với 291–300), lấy trung bình qua 5 seed. Quy tắc phán định: hiệu > +0,01 là "còn tăng", hiệu < −0,01 là "giảm", còn lại là "đi ngang". Quy tắc này chỉ để mô tả, không dùng để chọn.

| α = 1 | Vòng 250 | Vòng 300 | Hiệu | Trượt 10 vòng: 241–250 → 291–300 | Hiệu trượt (± std qua seed) | Số seed tăng | Phán định |
|---|---|---|---|---|---|---|---|
| off (300 vòng) | 0,770 | 0,766 | −0,004 | 0,769 → 0,768 | −0,001 ± 0,009 | 2/5 | đi ngang |
| clip-only | 0,762 | 0,757 | −0,005 | 0,762 → 0,753 | −0,009 ± 0,008 | 1/5 | đi ngang (hơi giảm) |
| ε = 8 | 0,720 | 0,719 | −0,001 | 0,719 → 0,719 | −0,000 ± 0,010 | 3/5 | đi ngang |
| ε = 4 | 0,698 | 0,701 | +0,003 | 0,696 → 0,700 | +0,004 ± 0,012 | 2/5 | đi ngang |
| ε = 2 | 0,673 | 0,683 | +0,010 | 0,672 → 0,683 | +0,012 ± 0,019 | 4/5 | còn tăng nhẹ |
| ε = 1 | 0,541 | 0,535 | −0,006 | 0,515 → 0,552 | +0,037 ± 0,106 | 3/5 | còn tăng, không ổn định giữa các seed |
| ε = 0,5 | 0,037 | 0,092 | +0,055 | 0,033 → 0,087 | +0,054 ± 0,107 | 4/5 | còn tăng (mới thoát pha đầu ở 2/5 seed) |

- **α = 1:** ε = 8 và ε = 4 đã đi ngang ở vòng 300. ε = 2 còn tăng nhẹ: +0,01 trong 50 vòng cuối, 4/5 seed tăng. Ở ε = 1, giá trị từng vòng không đổi (0,541 → 0,535), nhưng trung bình trượt còn tăng +0,037 với std 0,106 qua seed; nói cách khác, có seed còn tăng và có seed đã đi ngang hoặc dao động. ε = 0,5 rõ ràng chưa hội tụ.
- **α = 0,1** (cùng bảng CSV): ε = 8, 4, 2, 1 đều "còn tăng", với hiệu trượt +0,015, +0,033, +0,067 và +0,013. ε = 0,5 đứng yên ở 0,001 vì đã sụp ở 5/5 seed. Off và clip-only đi ngang.
- Thêm vòng ở cùng ε thì σ lại phải tăng, nên không chắc thêm vòng có giúp được hay không.

### Kiểm tra hợp lý: AUPRC theo ε

`results/e3_v2_monotonic_check.csv` cho hiệu cặp theo seed giữa hai mức liền nhau (off 300 vòng → clip-only → 8 → … → 0,5), kèm kiểm định t cặp.
- **AUPRC toàn cục** giảm ở **mọi** bước, ở cả hai α.
- **AUPRC ngân hàng tệ nhất** có một chỗ tăng: α = 0,1, ε từ 2 xuống 1, tăng +0,055 ± 0,124, chỉ 1/5 seed tăng, p = 0,37. Mức tăng này nằm trong nhiễu: 4/5 lần chạy ở ε = 1 đã sụp, và AUPRC theo ngân hàng vốn rất nhiễu.

### Hạn chế của v2 (cũng ghi trong LIMITATIONS.md)

- v2 là lần tinh chỉnh thứ hai, làm sau khi thấy v1 chưa hội tụ. Hình dùng lúc quyết định (`figures/e3_v1_by_round.pdf`) vẽ AUPRC **test**; đường val vẽ sau (`figures/e3_v1_by_round_val.pdf`) cho cùng chẩn đoán. Việc làm lại vẫn là một bậc tự do của nhà nghiên cứu.
- Tinh chỉnh dùng dữ liệu riêng tư và nằm ngoài ngân sách ε. Các seed tinh chỉnh 97–99 tách khỏi seed đánh giá 0–4.
- C = 1 và C = 3 cách nhau ít hơn std qua seed trên val.
- Ở C = 3, lập luận không dùng `pos_weight` yếu hơn so với v1.
- Kết luận so với tự train phụ thuộc mốc local: với MLP local 100 epoch, ε = 2 (α = 1) kém có ý nghĩa; với MLP local 300 epoch thì chưa (dùng kết luận yếu hơn). Ở α = 0,1, CI qua 5 seed rất rộng (±0,25–0,40).
- Ở vòng 300, ε ≤ 2 (α = 1) và mọi ε ở α = 0,1 vẫn còn tăng (mục "Đã đi ngang chưa"). Số của các ô này là ước lượng ở vòng 300, không phải mức tiệm cận.

## E3 v1 (phụ lục; bản đầu, chưa hội tụ ở vòng 100)

Tái tạo: `python src/run_e3.py --config configs/e3_v1.yaml --parts tune select check --jobs 12`, rồi `python src/run_e3.py --config configs/e3_v1.yaml --parts main sens --jobs 12`, rồi `python src/report_e3.py --config configs/e3_v1.yaml` (in mọi bảng dưới đây, và vẽ thêm AUPRC theo vòng); kiểm tra phụ về δ: `python scripts/delta_probe.py`. Quy ước giống E1/E2: test toàn cục cố định (`split_seed=2026`), seed 0–4, `min20`, 100 vòng, mô hình ở **vòng cuối**, AUPRC trên test toàn cục. DP mức mẫu, Poisson sampling, accountant RDP cộng dồn qua mọi vòng; ε toàn hệ = max_i ε_i (parallel composition), δ = 1e-6.

### Tóm tắt cho Chóc

DP tốn rất nhiều AUPRC trong bài toán này, và tốn nhiều hơn khi dữ liệu càng lệch giữa các ngân hàng. Ở α = 1, ε = 8 và ε = 4 vẫn giữ được 0,68 và 0,66 (so với 0,78 khi không có DP); ε = 2 còn 0,60, nhưng từ ε = 1 trở xuống mô hình gần như không học được gì (0,19 ở ε = 1, sụp hẳn ở ε = 0,5). Ở α = 0,1 sự sụt giảm đến sớm hơn nhiều: 0,52 ở ε = 8, 0,28 ở ε = 4, và 4/5 seed sụp ở ε = 2. So với MLP local 100 epoch (mốc chính từ 23/12/2026), FedAvg + DP của v1 kém hơn có ý nghĩa ở mọi ε hữu hạn khi α = 1 (ε = 8: −0,038 [−0,059; −0,017]); ở α = 0,1 thì không ở mức ε nào bằng được MLP local. (Với mốc cũ dừng sớm, ε = 8 ở α = 1 từng "ngang bằng": +0,005, CI −0,07 đến +0,08.) Cách giải thích hợp lý nhất là mất cân bằng lớp: với C = 1, gần như mọi gradient của mẫu gian lận bị cắt, một batch 512 trung bình chỉ có chưa tới 1 mẫu gian lận nên tín hiệu gian lận chỉ cỡ C, trong khi nhiễu là σC; thêm vào đó, ngân hàng nhỏ cần σ lớn gấp 5–10 lần ngân hàng lớn để có cùng ε. Phần lớn các lần chạy DP vẫn còn đang tăng ở vòng 100 sau một pha dài AUPRC ≈ 0, nên "sụp" ở đây nghĩa là chưa thoát khỏi pha đó trong 100 vòng, không phải phân kỳ. Clip-only (không nhiễu) chỉ làm mất 0,007–0,025 AUPRC, nên gần như toàn bộ chi phí đến từ nhiễu.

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

Tham chiếu (cùng test toàn cục, `min20`): MLP local 100 epoch 0,7164 ± 0,0204 (α = 1) và 0,6853 ± 0,0289 (α = 0,1); XGBoost local 0,7539 ± 0,0350 và 0,6673 ± 0,0861; MLP tập trung (dừng sớm) 0,7947; XGBoost tập trung 0,8469.

Hình: [figures/e3_v1_eps_auprc.pdf](../figures/e3_v1_eps_auprc.pdf) (hình 1, AUPRC toàn cục theo ε), [figures/e3_v1_eps_worst_bank.pdf](../figures/e3_v1_eps_worst_bank.pdf) (hình 2, ngân hàng tệ nhất), [figures/e3_v1_sigma_vs_n.pdf](../figures/e3_v1_sigma_vs_n.pdf) (hình 3, σ_i theo n_i).

### ε nhỏ nhất mà FedAvg + DP vẫn hơn MLP local

Hiệu cặp theo seed (FedAvg + DP − trung bình MLP local 100 epoch của 5 ngân hàng trong cùng seed), CI 95% theo t với 4 bậc tự do, p Holm qua 2 mức α (`results/e3_v1_vs_local.csv`; mốc XGBoost local: `e3_v1_vs_local_xgb_local.csv`; mốc cũ dừng sớm: `e3_v1_vs_local_earlystop.csv`). Cột cuối là số cặp (ngân hàng, seed) có `gain_global` > 0, tính như E2 (`results/e3_v1_bank_gain.csv`); định nghĩa xem mục tương ứng của v2.

| α | ε | Hiệu | CI 95% | p Holm | Số seed thắng | `gain_global` > 0 | − XGBoost local [CI 95%] |
|---|---|---|---|---|---|---|---|
| 1 | off | +0,066 | [+0,034; +0,098] | 0,009 | 5/5 | 21/25 | +0,028 [−0,029; +0,086] |
| 1 | clip-only | +0,059 | [+0,039; +0,078] | 0,002 | 5/5 | 20/25 | +0,021 [−0,035; +0,077] |
| 1 | 8 | −0,038 | [−0,059; −0,017] | 0,015 | 0/5 | 5/25 | −0,075 [−0,133; −0,017] |
| 1 | 4 | −0,059 | [−0,095; −0,024] | 0,020 | 0/5 | 2/25 | −0,097 [−0,160; −0,033] |
| 1 | 2 | −0,120 | [−0,177; −0,063] | 0,008 | 0/5 | 2/25 | −0,158 [−0,224; −0,092] |
| 0,1 | off | +0,056 | [−0,011; +0,122] | 0,081 | 4/5 | 20/25 | +0,074 [+0,004; +0,143] |
| 0,1 | clip-only | +0,031 | [−0,070; +0,132] | 0,44 | 4/5 | 14/25 | +0,049 [+0,015; +0,083] |
| 0,1 | 8 | −0,162 | [−0,393; +0,069] | 0,12 | 1/5 | 4/25 | −0,144 [−0,261; −0,028] |
| 0,1 | 4 | −0,409 | [−0,765; −0,052] | 0,033 | 1/5 | 3/25 | −0,391 [−0,659; −0,122] |

- **α = 1:** không có ε hữu hạn nào có hiệu trung bình dương; mọi ε từ 8 trở xuống kém MLP local 100 epoch có ý nghĩa (CI dưới 0). Với mốc cũ (dừng sớm), ε = 8 có hiệu +0,005 [−0,068; +0,079], tức "ngang bằng"; nhận định đó không còn.
- **α = 0,1:** không có ε hữu hạn nào mà hiệu trung bình dương. Ở ε = 8 CI còn chứa 0; từ ε = 4 trở xuống FedAvg + DP kém hơn rõ.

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

C = 3 tốt hơn C = 1 một chút ở mọi ε có học được (+0,02 đến +0,06). Trên seed 99 (val, ε = 4) thứ tự ngược lại (0,829 so với 0,822), tức tinh chỉnh trên một seed không đủ để phân biệt hai giá trị này. Kết luận chính không đổi: C = 3 cũng không hơn MLP local 100 epoch ở ε nào (ε = 8: 0,697 so với 0,716, chưa kiểm định), và cũng sụp ở ε = 0,5.

### Hạn chế (cũng ghi trong LIMITATIONS.md)

- Tinh chỉnh C, lr, batch dùng dữ liệu riêng tư, nằm ngoài ngân sách ε; dùng seed 99 tách khỏi seed đánh giá.
- Batch 2048 bị loại vì không khả thi ở α = 0,1, biết trước từ kích thước dữ liệu; kết quả ε = 1 không dùng để chọn.
- RDP là cận trên; accountant PRV cho ε thấp hơn khoảng 7–8 %.
- Nhiễu sinh từ bộ sinh có seed (`secure_mode=False`) để tái tạo được; không dùng cho triển khai thật.
- Số vòng (100) không tinh chỉnh cho DP; nhiều lần chạy DP chưa hội tụ ở vòng 100.
- Loss không có `pos_weight` (giữ như E1). Dưới cắt gradient theo từng mẫu, trọng số gần như không có tác dụng (mục "Vì sao không thêm `pos_weight`").
- MLP local dùng để so sánh không có DP.
