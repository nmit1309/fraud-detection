# E6 (bổ sung): vòng lặp tham gia với cấu hình DP v3

Câu hỏi: bản chính kết luận rằng khi có DP, ở α = 0,1 liên minh tan rã với mọi ε hữu hạn, kể cả khi k = 0. Kết luận đó đo với cấu hình DP v2. Với cấu hình v3 (ổn định hơn ở α = 0,1), liên minh có còn tan rã không?

**Trả lời: vẫn tan rã ở 28/30 cặp (hạt giống, ε).** Khi k = 0, liên minh tan rã ở cả 5 hạt giống 0–4 với cả ba mức ε đã chạy (8, 4 và 2), giống v2. Ở 5 hạt giống mới (5–9), số hạt giống tan rã là 4, 4 và 5. Ngoại lệ là hạt giống 8: còn cả 5 ngân hàng ở ε = 8 và 4 ngân hàng ở ε = 4.

Đây là phân tích bổ sung, làm sau khi đã thấy kết quả v2 và đã biết số ngân hàng muốn ở lại ở lần hỏi đầu của v3. Bản chính vẫn là v2 ([E6_LOOP_REPORT.md](E6_LOOP_REPORT.md)). Không file kết quả nào của v2 và không chữ nào trong bài bị đổi.

## Cách làm

- Luật rời, mốc tự train (MLP 100 epoch), chi phí c(ε; k) và lưới k lấy nguyên của bản chính.
- Chỉ đổi cấu hình DP sang v3: q = 0,1 ở mọi ngân hàng, 100 vòng, SGD với lr = 1, C = 3, δ = 1e-6. v3 không có ε ≤ 1 và không có dòng không DP.
- Liên minh đủ 5 ngân hàng lấy từ `results/ext3_dp_runs.csv`. Train thêm 62 liên minh con mà vòng lặp đi tới (`results/e6_loop_v3_runs.csv`).
- Chạy lại 4 lần của `ext3_dp_runs.csv` trên máy train liên minh con: AUPRC lệch tối đa 7e-9 (`results/e6_loop_v3_repro_check.csv`), nên dùng chung được.
- Hạt giống 0–4 so được với v2. Hạt giống 5–9 chỉ v3 có, nên báo riêng.
- Code, cấu hình và test được commit trước khi train. Hai cột `rows_kept` và `fraud_kept` ở mục "Vì sao" được thêm sau khi xem kết quả.

## Khi k = 0

Chi phí riêng tư bằng 0, nên bảng này không phụ thuộc dạng c(ε). Mỗi ô là số ngân hàng còn lại trên 25 (cộng qua 5 hạt giống), hỏi một lần → sau vòng lặp. Trong ngoặc là số hạt giống mà liên minh tan rã (`results/e6_loop_summary.csv`, `results/e6_loop_v3_summary.csv`).

| α | ε | v2, hạt giống 0–4 | v3, hạt giống 0–4 | v3, hạt giống 5–9 |
|---|---|---|---|---|
| 0,1 | 8 | 7 → 0 (5/5) | 16 → 0 (5/5) | 16 → 5 (4/5) |
| 0,1 | 4 | 5 → 0 (5/5) | 15 → 0 (5/5) | 12 → 4 (4/5) |
| 0,1 | 2 | 3 → 0 (5/5) | 10 → 0 (5/5) | 4 → 0 (5/5) |
| 1 | 8 | 12 → 9 (2/5) | 9 → 4 (3/5) | 9 → 2 (4/5) |
| 1 | 4 | 10 → 4 (4/5) | 9 → 4 (3/5) | 5 → 0 (5/5) |
| 1 | 2 | 6 → 0 (5/5) | 10 → 2 (4/5) | 4 → 0 (5/5) |

## Vì sao ở α = 0,1 vẫn tan rã

- **Lần hỏi đầu có nhiều ngân hàng muốn ở lại hơn, nhưng liên minh nhỏ hơn train ra mô hình kém hẳn.** Với v3 ở ε = 8, lần đầu còn 16/25 ngân hàng (v2: 7/25). Sau mỗi lần có ngân hàng rời, liên minh train lại; AUPRC của mô hình chung giảm ở 43/44 lần, trung bình −0,36 (ở α = 1: 19/21 lần, trung bình −0,03). Vì vậy các ngân hàng còn lại cũng hết lợi.
- **Phần mất đi chủ yếu là ca gian lận.** Ngân hàng tự train tốt nhất luôn rời trước. Ở α = 0,1, sau một lần rời, liên minh mới giữ trung bình 59 % số dòng nhưng chỉ 21 % số ca gian lận (`results/e6_loop_v3_exits.csv`). Ví dụ ở hạt giống 0, ε = 8, hai ngân hàng còn lại giữ 98 % số dòng và 11 % số ca gian lận, còn AUPRC giảm từ 0,689 xuống 0,001. Đây là quan sát, chưa có thí nghiệm riêng để tách nguyên nhân.
- **Nhận xét "v3 ổn định hơn ở α = 0,1" chỉ đo trên liên minh đủ 5 ngân hàng.** 60 lần chạy đó không lần nào sụp, nhưng 6/42 liên minh con ở α = 0,1 thì sụp (AUPRC ≤ 0,00335, định nghĩa như E3).

## Khi k > 0

Cấu hình v3, chi phí tuyến tính, cách ghi như bảng trên:

| α | ε | Hạt giống | k = 0,02 | 0,05 | 0,1 | 0,2 |
|---|---|---|---|---|---|---|
| 0,1 | 8 | 0–4 | 14 → 0 (5/5) | 10 → 0 (5/5) | 5 → 0 (5/5) | 4 → 0 (5/5) |
| 0,1 | 8 | 5–9 | 13 → 4 (4/5) | 11 → 0 (5/5) | 5 → 0 (5/5) | 2 → 0 (5/5) |
| 0,1 | 4 | 0–4 | 13 → 0 (5/5) | 13 → 0 (5/5) | 8 → 0 (5/5) | 5 → 0 (5/5) |
| 0,1 | 4 | 5–9 | 11 → 0 (5/5) | 10 → 0 (5/5) | 6 → 0 (5/5) | 4 → 0 (5/5) |
| 0,1 | 2 | 0–4 | 10 → 0 (5/5) | 7 → 0 (5/5) | 7 → 0 (5/5) | 5 → 0 (5/5) |
| 0,1 | 2 | 5–9 | 4 → 0 (5/5) | 3 → 0 (5/5) | 3 → 0 (5/5) | 2 → 0 (5/5) |
| 1 | 8 | 0–4 | 8 → 4 (3/5) | 6 → 4 (3/5) | 3 → 0 (5/5) | 2 → 0 (5/5) |
| 1 | 8 | 5–9 | 6 → 0 (5/5) | 3 → 0 (5/5) | 2 → 0 (5/5) | 0 → 0 (5/5) |
| 1 | 4 | 0–4 | 9 → 4 (3/5) | 8 → 4 (3/5) | 6 → 4 (3/5) | 4 → 0 (5/5) |
| 1 | 4 | 5–9 | 5 → 0 (5/5) | 4 → 0 (5/5) | 4 → 0 (5/5) | 2 → 0 (5/5) |
| 1 | 2 | 0–4 | 9 → 2 (4/5) | 8 → 2 (4/5) | 7 → 0 (5/5) | 6 → 0 (5/5) |
| 1 | 2 | 5–9 | 4 → 0 (5/5) | 4 → 0 (5/5) | 3 → 0 (5/5) | 2 → 0 (5/5) |

- **α = 0,1:** ở hạt giống 0–4 không còn ngân hàng nào, với mọi k và cả ba dạng chi phí. Ở hạt giống 5–9 chỉ còn 4/25 ngân hàng ở ε = 8, k = 0,02 (chi phí tuyến tính hoặc log).
- **α = 1:** câu "từ k = 0,05 thì tan rã" của bản chính chỉ đúng với v2. Với v3 ở hạt giống 0–4 và chi phí tuyến tính, vẫn còn 4/25 ngân hàng ở ε = 8, k = 0,05 và ở ε = 4, k = 0,1.
- Từ k = 0,2 không còn ngân hàng nào, với mọi α, ε, hạt giống và dạng chi phí.

## Khi đọc kết quả

- Không đọc thành "v3 tốt hơn v2". Ở α = 1, ε = 8, k = 0, v3 còn 4/25 ngân hàng, v2 còn 9/25.
- Các số đếm chỉ để mô tả, không phải kiểm định. Mỗi liên minh chỉ train một lần, và vài quyết định rất sát ngưỡng. Ngoại lệ ở hạt giống 8 cũng vậy: ngân hàng ở lại có lợi ít nhất chỉ hơn tự train 0,007 (ε = 8) và 0,002 (ε = 4, lần hỏi đầu).
- Các hạn chế của [E6_LOOP_REPORT.md](E6_LOOP_REPORT.md) vẫn còn: c(ε) và k là giả định, cả liên minh dùng chung một ε, ngân hàng đã rời thì không quay lại.

## Nếu nhóm muốn đưa vào bài

Sau lần chạy này, ba câu trong bản Word nói rằng vòng lặp chưa chạy với v3 không còn đúng. Câu thay đề xuất:

| Mục | Câu hiện tại | Câu thay |
|---|---|---|
| 7.4 | Cấu hình v3 (mục 6.4) giữ AUPRC ổn định hơn ở α = 0,1 nhưng chưa được chạy qua vòng lặp, nên kết luận ở α = 0,1 chỉ gắn với v2. | Phân tích bổ sung với cấu hình v3 (mục 6.4; chỉ chạy ε = 8, 4 và 2) cho kết quả gần giống ở α = 0,1: khi k = 0, liên minh tan rã ở cả 15 cặp (hạt giống, ε) của hạt giống 0–4 và ở 13/15 cặp của năm hạt giống mới (5–9). |
| 8.2 | nên kết luận này không phụ thuộc vào dạng c(ε); nó phụ thuộc vào cấu hình DP, và chưa được kiểm tra với v3. | nên kết luận này không phụ thuộc vào dạng c(ε). Với cấu hình v3, liên minh cũng tan rã ở 28/30 cặp (hạt giống, ε). |
| 9.6 | (3) chạy lại vòng lặp tham gia với cấu hình DP v3, tinh chỉnh DP riêng cho Sparkov và chạy E5 trên bộ này | (3) tinh chỉnh DP riêng cho Sparkov và chạy E5 trên bộ này |

Ý này còn nằm ở `paper/sections/06f-e6.tex`, `paper/sections/11b-phu-luc-bo-sung.tex`, bản tiếng Anh trên nhánh `feat/submission-en` (`paper_en/sections/08-results-incentives.tex`), `CLAUDE.md`, `LIMITATIONS.md` và `docs/EXT_REPORT.md` (sinh bằng `scripts/make_ext_report.py`). Nhánh này chưa sửa chỗ nào trong số đó.

## Tái tạo

```
$env:PYTHONIOENCODING = "utf-8"
python src/run_e6_loop_v3.py --smoke --jobs 2
python src/run_e6_loop_v3.py --parts check --jobs 4   # khoảng 10 phút
python src/run_e6_loop_v3.py --jobs 6                 # khoảng 40 phút trên i5-13400F; lần đã xong được bỏ qua khi chạy lại
python -m pytest -q tests/test_e6_loop_v3.py
```
