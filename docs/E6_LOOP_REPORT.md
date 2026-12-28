# E6 (bổ sung): vòng lặp tham gia

Câu hỏi: E6 hỏi từng ngân hàng **một lần**, với giả định cả 5 ngân hàng cùng ở lại. Nhưng khi một ngân hàng rời đi, mô hình chung phải train lại trên ít dữ liệu hơn, và lợi ích của những ngân hàng còn lại thay đổi. Nếu cứ lặp lại câu hỏi đó sau mỗi lần có người rời, liên minh cuối cùng còn bao nhiêu ngân hàng?

Quy ước giống E1–E6 (test toàn cục cố định, seed 0–4, `min20`, mô hình vòng cuối, mốc tự train là MLP 100 epoch).

### Tóm tắt cho Chóc

1. **Hỏi một lần thì đếm thừa số ngân hàng ở lại.** Không DP, k = 0,05: hỏi một lần còn 13 / 12 / 10 trên 25 ngân hàng (α = 100 / 1 / 0,1), sau vòng lặp chỉ còn 9 / 7 / 3. Từ k = 0,1, liên minh tan rã ở cả ba α và cả 5 seed.
2. **Có DP, α = 0,1: liên minh tan rã ở cả 5 seed với mọi ε hữu hạn, kể cả khi k = 0.** Khi k = 0 thì chi phí riêng tư bằng 0, nên kết luận này **không phụ thuộc vào dạng c(ε) được giả định**: nguyên nhân là DP làm AUPRC giảm. Ở 4 seed, ngay lần hỏi đầu đã chỉ còn tối đa 1 ngân hàng. Không DP thì còn 17/25.
3. **Có DP, α = 1: vẫn phụ thuộc vào chi phí.** Khi k = 0 còn 9/25 (ε = 8) và 4/25 (ε = 4), so với 12/25 khi không DP. Khi k = 0,02 và ε = 8 còn 8 / 6 / 0 trên 25 với chi phí tuyến tính / log / bão hoà. Với ε ≤ 2 hoặc k ≥ 0,05 thì tan rã ở cả 5 seed, cả ba dạng chi phí.
4. Khi viết: các số ở α = 0,1 và ở ε ≤ 2 là "trong ngân sách 300 vòng" (chưa hội tụ, xem E3). Các số đếm chỉ để mô tả, không phải kiểm định.

## Luật của vòng lặp

1. Bắt đầu từ liên minh đủ 5 ngân hàng, train FL ở một mức ε **chung**, được v(S, ε) = AUPRC test toàn cục ở vòng FL cuối.
2. Mỗi ngân hàng i trong liên minh tính U_i = v(S, ε) − AUPRC tự train của i − c(ε; k). Ngân hàng **rời khi U_i ≤ 0**; các ngân hàng hết lợi rời cùng lúc. Đã rời thì không quay lại.
3. Liên minh còn lại train lại từ đầu và quay về bước 2. Dừng khi không còn ai rời (liên minh **ổn định**). Còn ít hơn 2 ngân hàng thì liên minh **tan rã**.

c(ε; k), `eps_cap` = 16 và các mức k lấy nguyên của E6 (`configs/e6.yaml`). Sau vòng thứ nhất, số ngân hàng ở lại đúng bằng số cặp tham gia của E6 ở cùng ε ("hỏi một lần"); test kiểm tra điều này ở mọi ô.

Trong một vòng, mọi thành viên nhận cùng một mô hình và chịu cùng chi phí, nên ai rời chỉ phụ thuộc AUPRC tự train: **ngân hàng tự train tốt nhất luôn rời trước**.

- **Không DP** (α = 100; 1; 0,1): không cần train, vì E5 đã có giá trị của cả 32 liên minh (FedAvg 100 vòng). Chi phí bằng k ở cả 3 dạng.
- **Có DP** (α = 1; 0,1; ε = 0,5 đến 8, và ε = ∞ cùng cấu hình): cấu hình E3 v2 (300 vòng, C = 3, δ = 1e-6). Liên minh đủ 5 ngân hàng lấy của E3 v2; chỉ train thêm các liên minh con mà vòng lặp thật sự đi tới (41 lần, `results/e6_loop_runs.csv`).

## Không DP

Số ngân hàng còn lại, cộng qua 5 seed (trên 25): hỏi một lần → sau vòng lặp. Trong ngoặc là số seed mà liên minh tan rã (`results/e6_loop_summary.csv`).

| α | k = 0 | 0,02 | 0,05 | 0,1 | 0,2 | 0,4 |
|---|---|---|---|---|---|---|
| 100 | 25 → 25 | 24 → 24 | 13 → 9 (2/5) | 3 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) |
| 1 | 21 → 19 | 17 → 12 (2/5) | 12 → 7 (3/5) | 9 → 0 (5/5) | 1 → 0 (5/5) | 0 → 0 (5/5) |
| 0,1 | 20 → 19 | 17 → 12 (2/5) | 10 → 3 (4/5) | 5 → 0 (5/5) | 2 → 0 (5/5) | 0 → 0 (5/5) |

- **Hỏi một lần thì đếm thừa.** Chênh lệch lớn nhất ở α = 1, k = 0,1: hỏi một lần còn 9/25, sau vòng lặp không còn ai.
- **Vì sao liên minh co lại.** Trong 29 lần rời khác nhau (không tính lần tan rã), AUPRC của mô hình chung giảm ở 25 lần, trung bình 0,042 (`results/e6_loop_exits.csv`; theo α = 100 / 1 / 0,1: −0,034 / −0,038 / −0,055). Mô hình kém đi thì ngân hàng kế tiếp cũng hết lợi.
- **Từ k = 0,1, không liên minh nào đứng được**, dù rời theo thứ tự nào. Xét cả 26 liên minh từ 2 ngân hàng trở lên ở mỗi (α, seed), không có liên minh nào mà mọi thành viên đều có U > 0 (`results/e6_loop_stable.csv`).
- **Có khi liên minh tan rã dù vẫn còn một liên minh nhỏ hơn đứng được.** Ở α = 0,1, k = 0,02, cả 5 seed đều có liên minh ổn định, nhưng vòng lặp chỉ dừng lại ở một liên minh như vậy trong 3 seed. Rời lần lượt thì được 4 seed.

### Độ nhạy

Không DP, hỏi một lần → sau vòng lặp (trên 25). Dòng đầu là bản chính.

| Biến thể | k = 0,05: α = 100 | 1 | 0,1 | k = 0,1: α = 100 | 1 | 0,1 |
|---|---|---|---|---|---|---|
| **MLP 100 epoch, rời cùng lúc, rời khi U ≤ 0** | 13 → 9 | 12 → 7 | 10 → 3 | 3 → 0 | 9 → 0 | 5 → 0 |
| rời lần lượt (mỗi vòng một ngân hàng, U thấp nhất trước) | 13 → 13 | 12 → 7 | 10 → 3 | 3 → 0 | 9 → 0 | 5 → 0 |
| chịu lỗ nhẹ: rời khi U ≤ −0,02 | 21 → 21 | 17 → 12 | 15 → 3 | 10 → 0 | 9 → 4 | 6 → 0 |
| đòi lãi: rời khi U ≤ 0,02 | 10 → 0 | 11 → 7 | 8 → 3 | 1 → 0 | 5 → 0 | 4 → 0 |
| mốc MLP 300 epoch | 20 → 17 | 15 → 8 | 15 → 7 | 7 → 3 | 7 → 0 | 8 → 3 |
| mốc XGBoost | 7 → 2 | 7 → 2 | 9 → 9 | 3 → 0 | 4 → 2 | 9 → 7 |
| mốc chọn theo validation | 8 → 3 | 8 → 2 | 6 → 5 | 2 → 0 | 6 → 2 | 4 → 2 |
| mốc v({i}) của E5 | 21 → 18 | 17 → 14 | 15 → 4 | 2 → 0 | 11 → 6 | 7 → 0 |
| mốc MLP dừng sớm (cũ, có 5 ô sụp) | 23 → 23 | 16 → 13 | 18 → 14 | 15 → 10 | 9 → 2 | 14 → 9 |

- Ở mọi biến thể, vòng lặp để lại ít ngân hàng hơn hoặc bằng cách hỏi một lần. Khi rời cùng lúc thì điều này đúng sẵn theo định nghĩa; phần đáng chú ý là mức giảm.
- **Phụ thuộc mốc:** "tan rã hoàn toàn từ k = 0,1" đúng với mốc chính, cả hai thứ tự rời. Với mốc khác, ở k = 0,1 còn tối đa 7/25 (không tính mốc cũ), và ở k = 0,2 còn tối đa 2/25.

## Có DP

Cấu hình E3 v2 (300 vòng FL). Số ngân hàng còn lại (trên 25), chi phí **tuyến tính**, hỏi một lần → sau vòng lặp; trong ngoặc là số seed mà liên minh tan rã (`results/e6_loop_summary.csv`):

| α | ε | k = 0 | 0,02 | 0,05 | 0,1 | 0,2 | 0,4 |
|---|---|---|---|---|---|---|---|
| 1 | không DP | 20 → 12 (2/5) | 15 → 4 (4/5) | 12 → 0 (5/5) | 5 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) |
| 1 | 8 | 12 → 9 (2/5) | 10 → 8 (2/5) | 8 → 0 (5/5) | 5 → 0 (5/5) | 2 → 0 (5/5) | 0 → 0 (5/5) |
| 1 | 4 | 10 → 4 (4/5) | 8 → 3 (4/5) | 7 → 0 (5/5) | 6 → 0 (5/5) | 3 → 0 (5/5) | 2 → 0 (5/5) |
| 1 | 2 | 6 → 0 (5/5) | 6 → 0 (5/5) | 6 → 0 (5/5) | 6 → 0 (5/5) | 3 → 0 (5/5) | 2 → 0 (5/5) |
| 1 | 1 | 1 → 0 (5/5) | 1 → 0 (5/5) | 1 → 0 (5/5) | 1 → 0 (5/5) | 1 → 0 (5/5) | 1 → 0 (5/5) |
| 1 | 0,5 | 0 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) |
| 0,1 | không DP | 20 → 17 (1/5) | 15 → 7 (3/5) | 11 → 3 (4/5) | 4 → 0 (5/5) | 2 → 0 (5/5) | 0 → 0 (5/5) |
| 0,1 | 8 | 7 → 0 (5/5) | 6 → 0 (5/5) | 5 → 0 (5/5) | 4 → 0 (5/5) | 3 → 0 (5/5) | 1 → 0 (5/5) |
| 0,1 | 4 | 5 → 0 (5/5) | 5 → 0 (5/5) | 4 → 0 (5/5) | 4 → 0 (5/5) | 4 → 0 (5/5) | 2 → 0 (5/5) |
| 0,1 | 2 | 3 → 0 (5/5) | 3 → 0 (5/5) | 3 → 0 (5/5) | 3 → 0 (5/5) | 3 → 0 (5/5) | 3 → 0 (5/5) |
| 0,1 | 1 | 1 → 0 (5/5) | 1 → 0 (5/5) | 1 → 0 (5/5) | 1 → 0 (5/5) | 1 → 0 (5/5) | 1 → 0 (5/5) |
| 0,1 | 0,5 | 0 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) | 0 → 0 (5/5) |

Log và bão hoà chỉ khác bảng trên về "sau vòng lặp" ở α = 1, k = 0,02: với ε = 8 còn 6/25 (log) và 0 (bão hoà), với ε = 4 còn 0 (cả hai).

- **α = 0,1: tan rã với mọi ε hữu hạn, kể cả khi k = 0.** Ở 4 seed, ngay lần hỏi đầu đã chỉ còn tối đa 1 ngân hàng, vì mô hình chung có DP kém hơn mô hình tự train. Chỉ seed 2 còn 3–4 ngân hàng ở ε = 8, 4 và 2; liên minh đó train lại thì AUPRC giảm mạnh (ví dụ ε = 4: 0,720 → 0,029), nên cũng tan rã.
- **α = 1: một phần liên minh đứng được ở ε = 8 và 4 khi k ≤ 0,02.** Ở k = 0, số seed tan rã khi ε = 8 bằng khi không DP (2/5).
- **Ở α = 1, k = 0,02, ε = 8 còn nhiều ngân hàng hơn không DP (8 so với 4)** vì chi phí tuyến tính ở ε = 8 chỉ bằng nửa k. Với chi phí bão hoà (gần bằng k ở ε = 8) thì không còn ai. Đây là chỗ kết quả phụ thuộc vào dạng c(ε).
- **Khi có ngân hàng rời, mô hình chung thường kém đi** (`results/e6_loop_exits.csv`, mỗi lần rời khác nhau tính một lần):

| α | có DP: số lần AUPRC giảm | trung bình | không DP (300 vòng): số lần giảm | trung bình |
|---|---|---|---|---|
| 1 | 13/16 | −0,060 | 12/13 | −0,073 |
| 0,1 | 8/8 (đều ở seed 2) | −0,531 | 8/9 | −0,070 |

- **Cho liên minh chọn ε chung tốt nhất** (nhiều ngân hàng ở lại nhất) thì kết luận giữ nguyên: từ k = 0,05 (α = 1) và k = 0,1 (α = 0,1) không còn ai. Ở α = 0,1 luôn chọn không DP; ở α = 1 chọn không DP hoặc ε = 8 (`results/e6_loop_best_eps.csv`).
- **Kết quả nhạy với chênh lệch nhỏ về AUPRC.** Ví dụ α = 1, seed 2, k = 0: liên minh {2, 4} đứng được với ε = 8 (0,666) nhưng không đứng được khi không DP (0,587). Vì vậy đừng đọc chênh lệch vài ngân hàng giữa hai dòng như bằng chứng rằng DP có lợi.
- Dòng "không DP" ở đây (300 vòng) còn ít ngân hàng hơn bảng ở mục Không DP (E5, 100 vòng): ở α = 1, k = 0 là 12 so với 19. Hai điều giữ nguyên ở cả hai cấu hình (α = 1 và 0,1): vòng lặp để lại ít ngân hàng hơn hỏi một lần, và liên minh tan rã từ k = 0,1.

## Chạy lại trên máy khác

Các liên minh con được train trên máy khác với E3 v2, nên trước tiên chạy lại 4 lần của E3 v2 (đủ 5 ngân hàng; α = 1, seed 0 và α = 0,1, seed 1; mỗi ô một lần không DP và một lần có DP). AUPRC lệch tối đa 1,1e-8 (`results/e6_loop_repro_check.csv`), nên dùng chung được với kết quả E3 v2.

## Hạn chế

- Mọi hạn chế của E6 vẫn còn: c(ε), k và `eps_cap` là giả định; lợi ích đo trên test toàn cục; 5 seed, các số đếm chỉ để mô tả.
- Ngân hàng chỉ nhìn vòng hiện tại: không đoán trước người khác sẽ rời, không thương lượng, không quay lại.
- Cả liên minh dùng chung một mức ε. Mỗi ngân hàng một ε riêng thì chưa chạy.
- Phần không DP dùng FedAvg 100 vòng (E5), phần có DP dùng 300 vòng (E3 v2). Vì vậy số "hỏi một lần" khi không DP hơi khác nhau giữa hai phần (α = 1: 21 và 20).
- Đây là mô phỏng theo luật ở trên, không phải phân tích cân bằng của trò chơi.

## Tái tạo

```
$env:PYTHONIOENCODING = "utf-8"
python src/run_e6_loop.py --smoke
python src/run_e6_loop.py --parts nodp            # không train
python src/run_e6_loop.py --parts dp --jobs 3     # khoảng 2 đến 2,5 giờ trên i5-13400F; lần đã xong được bỏ qua khi chạy lại
python src/run_e6_loop.py --parts check --jobs 1
python -m pytest -q tests/test_e6_loop.py
```
