# E2: FL trên dữ liệu non-IID (FedAvg và FedProx)

Tái tạo: `python src/run_e2.py --jobs 8`, rồi `python src/report_e2.py` (bảng mean ± std, hình) và `python src/report_fl_vs_local.py` (hiệu FL − mốc local kèm CI, p, p Holm: `results/fl_vs_local.csv`). Quy ước giống E1: test toàn cục cố định (`split_seed=2026`), seed 0–4, mô hình ở vòng cuối, AUPRC trên test toàn cục. `min20` là bản chính, `pure` ở phụ lục.

> **Đổi mốc local (23/12/2026).** Trước đây MLP local là bản dừng sớm (patience 5, trần 30 epoch). Ở 5/50 ô `min20` (α = 1: seed 0 ngân hàng 3; α = 0,1: seed 0 ngân hàng 0 và 1, seed 1 ngân hàng 0, seed 4 ngân hàng 0), bản này dừng ở epoch 6 với epoch tốt nhất = 1, AUPRC chỉ 0,001–0,015, làm lợi ích của FL bị thổi phồng. Mốc chính bây giờ là **MLP local 100 epoch cố định, lấy epoch cuối, không dùng val** (`results/e1_local_ep100_*.csv`), cùng giao thức với FedAvg (100 vòng × 1 epoch, mô hình cuối). Quy tắc này được chọn **sau** khi phát hiện lỗi dừng sớm và khi đã có số E5 (xem `LIMITATIONS.md`). Số theo mốc cũ: `results/e2_bank_gain_earlystop.csv`, `e2_bank_gain_summary_earlystop.csv`.

## Tóm tắt cho Chóc

1. **Luận điểm chính (thu hẹp): FedAvg cải thiện so với MLP local cùng kiến trúc; ở phần lớn thiết lập, chưa chứng minh được lợi thế so với mô hình local tốt nhất** (ở đây là XGBoost local và local chọn theo validation).
   - So với MLP local 100 epoch: +0,062 (α = 100), +0,066 (α = 1), +0,056 (α = 0,1). CI 95 % nằm trên 0 ở α = 100 và 1 (p Holm 0,005 và 0,009), chứa 0 ở α = 0,1 (p Holm 0,081). `gain_global` > 0 ở 25 / 21 / 20 trên 25 cặp (ngân hàng, seed).
   - So với XGBoost local: +0,027 [−0,008; +0,063], +0,028 [−0,029; +0,086], +0,074 [+0,004; +0,143]; p gốc 0,099 / 0,243 / 0,043; p Holm 0,197 / 0,243 / 0,129. Chỉ α = 0,1 có p gốc < 0,05, và không còn ý nghĩa sau hiệu chỉnh Holm. FedAvg thắng 15 / 13 / 14 trên 25 cặp.
   - So với local chọn theo validation (mỗi ngân hàng chọn MLP 100 epoch hoặc XGBoost theo AUPRC val của chính nó): +0,031 / +0,039 / +0,026, p Holm 0,22 / 0,22 / 0,38. **Mốc này kém XGBoost local ở α = 100 và α = 1** (0,775 so với 0,779; 0,743 so với 0,754), chỉ hơn ở α = 0,1 (0,715 so với 0,667). Vì vậy nó không phải mốc local mạnh nhất ở mọi α (tên cũ "local tốt nhất" đã bỏ).
   - Bỏ ý "dữ liệu càng lệch thì FL càng có ích". Với mốc mới, hiệu FedAvg − MLP local gần như không đổi theo α (+0,062 / +0,066 / +0,056). Mức +0,19 ở α = 0,1 trước đây phần lớn đến từ 4 ô MLP local sụp.
2. FedProx (mu = 0,01, chọn trên val gộp của seed 0) cao hơn FedAvg ở α = 1 (+0,024) và α = 0,1 (+0,030), còn ở α = 100 thì không khác. Mức cải thiện này nhỏ hơn độ lệch chuẩn của hiệu theo seed (± 0,038 và ± 0,046): FedProx chỉ thắng 4/5 và 3/5 seed, kiểm định t cặp cho p ≈ 0,2 (p Holm 0,64), nên chưa kết luận được là FedProx có giúp. Ở α = 0,1, phần lớn lợi ích nằm ở seed 0, cũng là seed dùng để chọn mu; bỏ seed 0 thì hiệu chỉ còn khoảng +0,018. FedProx − XGBoost local ở α = 1 là +0,053 [+0,019; +0,087] (p Holm 0,037). Con số này không dùng cho luận điểm chính, vì mu được chọn trên seed 0 (cũng nằm trong tập đánh giá) và FedProx không hơn FedAvg có ý nghĩa thống kê.
3. Giả thuyết "bị lấn át" chỉ đúng một phần. Ở `pure`, α = 0,1, tổng hợp đều (1/K) cải thiện rõ seed 0, 1, 4 (+0,22 đến +0,36) nhưng làm seed 3 tệ đi (−0,11). Ở `min20`, α = 0,1, tổng hợp đều thắng cả 5/5 seed (+0,039 [+0,008; +0,070], p = 0,024). Đây là bằng chứng chẩn đoán, không phải phương pháp mới của bài.

## Bảng chính: `min20`, AUPRC test toàn cục, mean ± std qua 5 seed

| α | MLP local (100 epoch) | XGBoost local | local chọn theo validation | FedAvg | FedProx (mu = 0,01) | FedAvg-uniform |
|---|---|---|---|---|---|---|
| 100 | 0,7442 ± 0,0060 | 0,7788 ± 0,0191 | 0,7748 ± 0,0167 | 0,8062 ± 0,0155 | 0,8053 ± 0,0132 | – |
| 1 | 0,7164 ± 0,0204 | 0,7539 ± 0,0350 | 0,7431 ± 0,0300 | 0,7823 ± 0,0203 | 0,8067 ± 0,0198 | – |
| 0,1 | 0,6853 ± 0,0289 | 0,6673 ± 0,0861 | 0,7153 ± 0,0484 | 0,7408 ± 0,0341 | 0,7712 ± 0,0253 | 0,7798 ± 0,0101 |

Mốc local là trung bình 5 ngân hàng trong mỗi seed, rồi mới lấy mean ± std qua seed (`results/e1_local_mlp_versions.csv`, `results/e2_main_table_min20.csv`). Tham chiếu: MLP tập trung (bản chính, dừng sớm), gộp 3 α: **0,7947 ± 0,0283**; XGBoost tập trung 0,8469 ± 0,0059 (15 lần chạy mỗi mô hình; về lý thuyết không phụ thuộc α).

Hiệu cặp theo seed (FL − mốc trong cùng seed), CI 95 % theo t (4 bậc tự do), p của kiểm định t cặp, p Holm qua 3 mức α trong cùng một (FL, mốc). "Cặp thắng" là số cặp (ngân hàng, seed) có `gain_global` > 0 (`results/fl_vs_local.csv`):

| So sánh | α | Hiệu | CI 95 % | p | p Holm | Seed thắng | Cặp thắng |
|---|---|---|---|---|---|---|---|
| FedAvg − MLP local | 100 | +0,0619 | [+0,0393; +0,0846] | 0,0016 | 0,0049 | 5/5 | 25/25 |
| | 1 | +0,0659 | [+0,0340; +0,0978] | 0,0046 | 0,0092 | 5/5 | 21/25 |
| | 0,1 | +0,0555 | [−0,0108; +0,1218] | 0,0806 | 0,0806 | 4/5 | 20/25 |
| FedAvg − XGBoost local | 100 | +0,0274 | [−0,0081; +0,0628] | 0,0987 | 0,1973 | 4/5 | 15/25 |
| | 1 | +0,0285 | [−0,0293; +0,0862] | 0,2430 | 0,2430 | 3/5 | 13/25 |
| | 0,1 | +0,0736 | [+0,0037; +0,1434] | 0,0431 | 0,1292 | 5/5 | 14/25 |
| FedAvg − local chọn theo validation | 100 | +0,0314 | [−0,0049; +0,0676] | 0,0740 | 0,2221 | 4/5 | 17/25 |
| | 1 | +0,0392 | [−0,0077; +0,0861] | 0,0811 | 0,2221 | 5/5 | 13/25 |
| | 0,1 | +0,0255 | [−0,0465; +0,0975] | 0,3808 | 0,3808 | 3/5 | 14/25 |
| FedProx − FedAvg | 100 | −0,0008 | [−0,0262; +0,0246] | 0,9328 | 0,9328 | 4/5 | – |
| | 1 | +0,0244 | [−0,0232; +0,0720] | 0,2281 | 0,6359 | 4/5 | – |
| | 0,1 | +0,0303 | [−0,0264; +0,0871] | 0,2120 | 0,6359 | 3/5 | – |
| FedAvg-uniform − FedAvg | 0,1 | +0,0390 | [+0,0084; +0,0696] | 0,0241 | – | 5/5 | – |

- FedProx trừ từng mốc local (`fl = fedprox_100`) và FedAvg trừ các mốc phụ (MLP local 300 epoch, MLP local dừng sớm, hồi quy logistic local, v({i}) của E5) nằm trong `results/fl_vs_local.csv`. Với MLP local 300 epoch (độ nhạy), FedAvg hơn có ý nghĩa ở cả 3 α (α = 0,1: +0,088 [+0,017; +0,159]); với mốc chính 100 epoch thì α = 0,1 chưa có ý nghĩa. Theo quy ước, hai bản khác nhau thì dùng kết luận yếu hơn (100 epoch).
- XGBoost local và local chọn theo validation dùng val của chính ngân hàng (dừng sớm, chọn mô hình). FedAvg và MLP local 100 epoch thì lấy mô hình cuối, không dùng val. Cận trên "chọn theo test" (mỗi ngân hàng lấy mô hình tốt hơn **trên test**; không triển khai được, chỉ là cận) là 0,787 / 0,776 / 0,748, và FedAvg − cận này là +0,020 / +0,007 / −0,007, CI chứa 0 (`results/local_best_summary.csv`, dòng `oracle_test_bound` của `fl_vs_local.csv`).

## Phụ lục: `pure`

| α | MLP local (100 epoch) | XGBoost local | FedAvg | FedProx (mu = 0,01) | FedAvg-uniform | FedAvg − MLP local (cặp) | FedProx − FedAvg (cặp) | uniform − FedAvg (cặp) |
|---|---|---|---|---|---|---|---|---|
| 100 | 0,7362 ± 0,0125 | 0,7995 ± 0,0139 | 0,8099 ± 0,0076 | 0,8048 ± 0,0104 | – | +0,0737 ± 0,0094 (5/5 seed) | −0,0051 ± 0,0092 (1/5) | – |
| 1 | 0,6875 ± 0,0643 | 0,7175 ± 0,0664 | 0,7993 ± 0,0129 | 0,8055 ± 0,0235 | – | +0,1118 ± 0,0749 (5/5) | +0,0062 ± 0,0361 (3/5) | – |
| 0,1 | 0,3369 ± 0,2093 | 0,2557 ± 0,1277 | 0,3416 ± 0,2677 | 0,5529 ± 0,3113 | 0,5056 ± 0,2226 | +0,0047 ± 0,3548 (3/5) | +0,2114 ± 0,1899 (4/5) | +0,1641 ± 0,2136 (3/5) |

MLP tập trung (dừng sớm), gộp 3 α: 0,7988 ± 0,0220. Ở seed 0, FedProx vẫn sụp như FedAvg (0,0009), nên ô này không được tính là "tốt hơn". Mốc local chọn theo validation chỉ có cho `min20`.

## Hình

![Hội tụ](../figures/e2_convergence.png)

`figures/e2_convergence.pdf`: AUPRC test toàn cục theo vòng của FedAvg (log của E1), dải ± std qua 5 seed. Ở `min20`, α = 0,1 thấp hơn khoảng 0,06 và dao động mạnh hơn. Ở `pure`, α = 0,1 có dải rất rộng vì có seed sụp hẳn. Số liệu: `results/e2_convergence_table.csv`.

![Lợi ích theo ngân hàng](../figures/e2_bank_gain.png)

`figures/e2_bank_gain.pdf`: `gain_global` của từng (ngân hàng, seed) theo số ca gian lận trong train (mốc MLP local 100 epoch). Ngân hàng ít gian lận được lợi nhiều hơn (tương quan hạng −0,23 / −0,69 / −0,44 ở α = 100 / 1 / 0,1, gộp 25 cặp). Ở `min20` không có điểm âm ở α = 100. Ở α = 1 có 4 điểm âm (−0,032 đến −0,005, ngân hàng có 45–128 ca gian lận). Ở α = 0,1 có 5 điểm âm (−0,052 đến −0,007): 3 điểm là ngân hàng có nhiều gian lận (177–207 ca), tự train đã tốt hơn mô hình chung; 2 điểm còn lại (17 và 42 ca) thuộc seed 0, nơi FedAvg thấp nhất (0,688). Ở `pure`, α = 0,1, khi FedAvg sụp hoặc yếu (seed 0, 1, 3, 4), mọi ngân hàng có MLP local dùng được đều bị thiệt, kể cả ngân hàng chỉ có 1–2 ca (seed 4).

## Lợi ích theo ngân hàng (A2)

`results/e2_bank_gain.csv`, định dạng cột trong [HANDOFF_HUNG.md](HANDOFF_HUNG.md); mốc local là MLP local 100 epoch (mốc cũ: `results/e2_bank_gain_earlystop.csv`). **Chỉ số chính là `gain_global`**. `gain_own` quá nhiễu: độ rộng CI trung vị là 0,18–0,30, và CI chỉ nằm hẳn trên 0 ở 0–7 trên 25 cặp. `gain_own` > 0 ở 16 / 18 / 13 trên 25 cặp (`min20`, α = 100 / 1 / 0,1), ít hơn `gain_global`.

| variant | α | gain_global > 0 | gain_global nhỏ nhất | trung vị | mốc cũ: gain_global > 0 |
|---|---|---|---|---|---|
| min20 | 100 | 25/25 | +0,0044 | +0,056 | 25/25 |
| min20 | 1 | 21/25 | −0,0320 | +0,045 | 24/25 |
| min20 | 0,1 | 20/25 | −0,0516 | +0,033 | 21/25 |
| pure | 100 | 25/25 | +0,0322 | +0,073 | 25/25 |
| pure | 1 | 25/25 | +0,0067 | +0,067 | 25/25 |
| pure | 0,1 | 12/25 | −0,7411 | −0,001 | 11/25 |

Mọi số AUPRC lấy từ E1 (FedAvg) và `results/e1_local_ep100_runs.csv` (MLP local). FedAvg và MLP local được chạy lại chỉ để có dự đoán cho CI bootstrap cặp. Cả 30 lần chạy lại FedAvg trùng E1 tới 1e-16, kể cả từng vòng (`results/e2_fedavg_repro_check.csv`); MLP local chạy lại trùng `e1_local_ep100_runs.csv` (lệch tối đa 1,1e-16). `run_e2.py` dừng nếu có lệch.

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
