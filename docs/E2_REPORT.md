# E2: FL trên dữ liệu non-IID (FedAvg và FedProx)

Tái tạo: `python src/run_e2.py --jobs 8`, rồi `python src/report_e2.py` (in mọi bảng dưới đây). Quy ước giống E1: test toàn cục cố định (`split_seed=2026`), seed 0–4, mô hình ở vòng cuối, AUPRC trên test toàn cục. `min20` là bản chính, `pure` ở phụ lục.

## Tóm tắt cho Chóc

Với `min20`, FedProx (mu = 0,01, chọn trên val gộp) cho AUPRC cao hơn FedAvg ở α = 1 (+0,024) và α = 0,1 (+0,030), còn ở α = 100 thì không khác. Mức cải thiện này nhỏ hơn độ lệch chuẩn của hiệu theo seed (± 0,038 và ± 0,046): FedProx chỉ thắng 4/5 và 3/5 seed, kiểm định t cặp cho p ≈ 0,2, nên chưa kết luận được là FedProx có giúp. Ở α = 0,1, phần lớn lợi ích nằm ở seed 0, cũng là seed dùng để chọn mu; bỏ seed 0 thì hiệu chỉ còn khoảng +0,018. Điều đã chắc chắn là FL có ích: FedAvg hơn MLP local từ 0,10 đến 0,19 AUPRC ở mọi α, và `gain_global` dương với 21–25 trên 25 cặp (ngân hàng, seed). Giả thuyết "bị lấn át" chỉ đúng một phần. Ở `pure`, α = 0,1, tổng hợp đều (1/K) cải thiện rõ seed 0, 1, 4 (+0,22 đến +0,36) nhưng làm seed 3 tệ đi (−0,11). Ở `min20`, α = 0,1, tổng hợp đều thắng cả 5/5 seed (+0,039 ± 0,025, p = 0,02). Đây là bằng chứng chẩn đoán, không phải phương pháp mới của bài.

## Bảng chính: `min20`, AUPRC test toàn cục, mean ± std qua 5 seed

| α | MLP local | FedAvg | FedProx (mu = 0,01) | FedAvg-uniform | FedProx − FedAvg (cặp theo seed) | uniform − FedAvg (cặp) |
|---|---|---|---|---|---|---|
| 100 | 0,7013 ± 0,0220 | 0,8062 ± 0,0155 | 0,8053 ± 0,0132 | – | −0,0008 ± 0,0205 (4/5 seed tốt hơn) | – |
| 1 | 0,6738 ± 0,0661 | 0,7823 ± 0,0203 | 0,8067 ± 0,0198 | – | +0,0244 ± 0,0384 (4/5) | – |
| 0,1 | 0,5473 ± 0,0877 | 0,7408 ± 0,0341 | 0,7712 ± 0,0253 | 0,7798 ± 0,0101 | +0,0303 ± 0,0457 (3/5) | +0,0390 ± 0,0247 (5/5) |

Tham chiếu: MLP tập trung (bản chính, dừng sớm), gộp 3 α: **0,7947 ± 0,0283** (15 lần chạy). Về lý thuyết số này không phụ thuộc α. MLP local là trung bình 5 ngân hàng trong mỗi seed, rồi mới lấy mean ± std qua seed. Kiểm định t cặp cho FedProx so với FedAvg: p = 0,93 / 0,23 / 0,21 (α = 100 / 1 / 0,1); cho uniform ở α = 0,1: p = 0,024.

## Phụ lục: `pure`

| α | MLP local | FedAvg | FedProx (mu = 0,01) | FedAvg-uniform | FedProx − FedAvg (cặp) | uniform − FedAvg (cặp) |
|---|---|---|---|---|---|---|
| 100 | 0,7060 ± 0,0178 | 0,8099 ± 0,0076 | 0,8048 ± 0,0104 | – | −0,0051 ± 0,0092 (1/5) | – |
| 1 | 0,6220 ± 0,0627 | 0,7993 ± 0,0129 | 0,8055 ± 0,0235 | – | +0,0062 ± 0,0361 (3/5) | – |
| 0,1 | 0,2870 ± 0,2055 | 0,3416 ± 0,2677 | 0,5529 ± 0,3113 | 0,5056 ± 0,2226 | +0,2114 ± 0,1899 (4/5) | +0,1641 ± 0,2136 (3/5) |

MLP tập trung (dừng sớm), gộp 3 α: 0,7988 ± 0,0220. Ở seed 0, FedProx vẫn sụp như FedAvg (0,0009), nên ô này không được tính là "tốt hơn".

## Hình

![Hội tụ](../figures/e2_convergence.png)

`figures/e2_convergence.pdf`: AUPRC test toàn cục theo vòng của FedAvg (log của E1), dải ± std qua 5 seed. Ở `min20`, α = 0,1 thấp hơn khoảng 0,06 và dao động mạnh hơn. Ở `pure`, α = 0,1 có dải rất rộng vì có seed sụp hẳn. Số liệu: `results/e2_convergence_table.csv`.

![Lợi ích theo ngân hàng](../figures/e2_bank_gain.png)

`figures/e2_bank_gain.pdf`: `gain_global` của từng (ngân hàng, seed) theo số ca gian lận trong train. Ngân hàng ít gian lận được lợi nhiều nhất. Mọi điểm âm đều ở α = 0,1, trừ một điểm ở α = 1 (−0,003). Ở `min20`, các điểm âm đều nhỏ (≥ −0,07), và phần lớn là ngân hàng có nhiều gian lận (177–207 ca): tự train một mình đã tốt hơn mô hình chung. Ở `pure`, khi FedAvg sụp (seed 0, 1, 3, 4), mọi ngân hàng có MLP local dùng được đều bị thiệt, kể cả ngân hàng chỉ có 1–2 ca.

## Lợi ích theo ngân hàng (A2)

`results/e2_bank_gain.csv`, định dạng cột trong [HANDOFF_HUNG.md](HANDOFF_HUNG.md). **Chỉ số chính là `gain_global`**. `gain_own` quá nhiễu: độ rộng CI trung vị là 0,21–0,40, và CI chỉ nằm hẳn trên 0 ở 1–7 trên 25 cặp.

| variant | α | gain_global > 0 | gain_global nhỏ nhất | trung vị |
|---|---|---|---|---|
| min20 | 100 | 25/25 | +0,0399 | +0,110 |
| min20 | 1 | 24/25 | −0,0029 | +0,081 |
| min20 | 0,1 | 21/25 | −0,0679 | +0,107 |
| pure | 100 | 25/25 | +0,0529 | +0,101 |
| pure | 1 | 25/25 | +0,0375 | +0,098 |
| pure | 0,1 | 11/25 | −0,7202 | −0,001 |

Mọi số AUPRC lấy từ E1. FedAvg và MLP local được chạy lại chỉ để có dự đoán cho CI bootstrap cặp; cả 30 lần chạy lại trùng E1 tới 1e-16, kể cả từng vòng (`results/e2_fedavg_repro_check.csv`).

## Độ lệch client (A3)

Mean qua các ngân hàng của ‖wᵢ − w‖ / ‖w‖, với w là mô hình toàn cục sau khi tổng hợp vòng đó (`results/e2_drift.csv`, hình `figures/e2_drift.pdf`). Vì việc chạy lại để có CI đã bao gồm cả 5 seed, số dưới đây là của 5 seed chứ không chỉ 1. Ở vòng 1, α = 0,1 lệch 0,27, so với 0,04 ở α = 100. Sau khoảng 30 vòng, ba mức α về cùng một mức (0,014–0,021 trong 10 vòng cuối), không còn thứ tự theo α. FedProx với mu = 0,01 không làm giảm độ lệch cuối (`results/e2_drift_by_method.csv`): số hạng proximal ở mức này rất yếu.

## Chọn mu (B3)

FedProx, α = 0,1, `min20`, seed 0. Chọn theo AUPRC val gộp của mô hình ở vòng cuối (`results/e2_fedprox_mu_sweep.csv`). Hàng mu = 0 là FedAvg của E1, chỉ để đối chiếu.

| mu | AUPRC val (vòng cuối) | AUPRC test (vòng cuối) | |
|---|---|---|---|
| 0 (FedAvg) | 0,7009 | 0,6879 | |
| 0,001 | 0,7517 | 0,6965 | |
| **0,01** | **0,8039** | **0,7690** | chọn |
| 0,1 | 0,7737 | 0,7021 | |
| 1 | 0,0541 | 0,0359 | sụp |

Mu chỉ được chọn trên một seed. Seed 0 vẫn nằm trong lưới đánh giá: test không được dùng để chọn, nhưng việc chọn mu theo val của seed 0 có thể đã thiên về seed này.

## Kiểm tra giả thuyết "bị lấn át" (C, chẩn đoán)

α = 0,1, `pure`, từng seed (`results/e2_alpha0.1_pure_by_seed.csv`):

| seed | FedAvg (samples, E1) | FedAvg-uniform | FedProx | % train của ngân hàng ≥ 20 ca | ngân hàng có gian lận (id: số ca/n_train) |
|---|---|---|---|---|---|
| 0 | 0,0009 | 0,3596 | 0,0009 | 1,6 | 0: 5/1416; 1: 38/1292; 4: 222/1194 |
| 1 | 0,2438 | 0,4618 | 0,6372 | 5,7 | 2: 262/8995; 3: 2/101299 |
| 2 | 0,7416 | 0,7368 | 0,7528 | 25,0 | 0: 259/39741; 1: 5/66616; 4: 1/21681 |
| 3 | 0,3495 | 0,2393 | 0,6831 | 4,5 | 1: 264/7075 |
| 4 | 0,3720 | 0,7307 | 0,6906 | 3,4 | 0: 30/2634; 1: 2/95785; 2: 165/1127; 3: 68/1624; 4: 1/57712 |

Ở 4 seed mà ngân hàng giữ gian lận chỉ chiếm ≤ 6 % train (0, 1, 3, 4), tổng hợp đều tăng AUPRC rõ ở seed 0, 1, 4 nhưng làm giảm ở seed 3. Seed 2, nơi tỷ trọng này đã là 25 %, gần như không đổi. Seed 3 là phản ví dụ: tổng hợp đều nâng trọng số của ngân hàng duy nhất có gian lận từ 4,5 % lên 20 %, vậy mà kết quả vẫn tệ hơn. Như vậy, trọng số tổng hợp chỉ giải thích được một phần hiện tượng sụp.
