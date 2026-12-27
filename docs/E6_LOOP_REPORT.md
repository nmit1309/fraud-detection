# E6 (bổ sung): vòng lặp tham gia

Câu hỏi: E6 hỏi từng ngân hàng **một lần**, với giả định cả 5 ngân hàng cùng ở lại. Nhưng khi một ngân hàng rời đi, mô hình chung phải train lại trên ít dữ liệu hơn, và lợi ích của những ngân hàng còn lại thay đổi. Nếu cứ lặp lại câu hỏi đó sau mỗi lần có người rời, liên minh cuối cùng còn bao nhiêu ngân hàng?

Quy ước giống E1–E6 (test toàn cục cố định, seed 0–4, `min20`, mô hình vòng cuối, mốc tự train là MLP 100 epoch).

### Tóm tắt cho Chóc
@@SUMMARY@@

## Luật của vòng lặp

1. Bắt đầu từ liên minh đủ 5 ngân hàng, train FL ở một mức ε **chung**, được v(S, ε) = AUPRC test toàn cục ở vòng FL cuối.
2. Mỗi ngân hàng i trong liên minh tính U_i = v(S, ε) − AUPRC tự train của i − c(ε; k). Ngân hàng **rời khi U_i ≤ 0**; các ngân hàng hết lợi rời cùng lúc. Đã rời thì không quay lại.
3. Liên minh còn lại train lại từ đầu và quay về bước 2. Dừng khi không còn ai rời (liên minh **ổn định**). Còn ít hơn 2 ngân hàng thì liên minh **tan rã**.

c(ε; k), `eps_cap` = 16 và các mức k lấy nguyên của E6 (`configs/e6.yaml`). Sau vòng thứ nhất, số ngân hàng ở lại đúng bằng số cặp tham gia của E6 ở cùng ε ("hỏi một lần"); test kiểm tra điều này ở mọi ô.

Trong một vòng, mọi thành viên nhận cùng một mô hình và chịu cùng chi phí, nên ai rời chỉ phụ thuộc AUPRC tự train: **ngân hàng tự train tốt nhất luôn rời trước**.

- **Không DP** (α = 100; 1; 0,1): không cần train, vì E5 đã có giá trị của cả 32 liên minh (FedAvg 100 vòng). Chi phí bằng k ở cả 3 dạng.
- **Có DP** (α = 1; 0,1; ε = 0,5 đến 8, và ε = ∞ cùng cấu hình): cấu hình E3 v2 (300 vòng, C = 3, δ = 1e-6). Liên minh đủ 5 ngân hàng lấy của E3 v2; chỉ train thêm các liên minh con mà vòng lặp thật sự đi tới (@@NRUNS@@ lần, `results/e6_loop_runs.csv`).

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

@@DP@@

## Chạy lại trên máy khác

@@REPRO@@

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
python src/run_e6_loop.py --parts dp --jobs 3     # khoảng @@HOURS@@ trên i5-13400F; lần đã xong được bỏ qua khi chạy lại
python src/run_e6_loop.py --parts check --jobs 1
python -m pytest -q tests/test_e6_loop.py
```
