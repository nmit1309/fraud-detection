# Quy tắc cho các thí nghiệm bổ sung (viết trước khi chạy, 28/12/2026)

Mục đích: giảm ba hạn chế trong bài. Quy tắc dưới đây được ghi trước khi chạy; mọi kết quả đều được báo, kể cả khi làm yếu kết luận đang có. File này không sửa sau khi có kết quả; điểm lệch so với quy tắc ghi ở `docs/EXT_REPORT.md`.

Đã biết trước khi viết: toàn bộ kết quả hạt giống 0–4 của E1–E6, và μ = 0,01 được chọn trên hạt giống 0.

## A. Chọn lại μ của FedProx trên hạt giống tách riêng

- Lưới μ ∈ {0,001; 0,01; 0,1; 1}, α = 0,1, min20: giống hệt lần chọn cũ. Chỉ đổi hạt giống từ 0 sang 97, 98, 99.
- Tiêu chí: AUPRC trên val gộp ở vòng cuối, trung bình 3 hạt giống; hòa thì lấy μ nhỏ hơn. Test không được dùng để chọn.
- μ được chọn áp cho mọi α. Nếu khác 0,01 thì chạy lại FedProx cả hạt giống 0–4, và bản này thay bản cũ.

## B. Thêm hạt giống 5–9 cho phần không DP

- ULB, min20, α = 100 / 1 / 0,1: FedAvg 100 vòng, FedProx (μ từ phần A), MLP cục bộ 100 epoch, XGBoost cục bộ (2 luồng). Cấu hình khác giữ nguyên.
- Dừng ở đúng 10 hạt giống, không thêm nữa dù kết quả thế nào.
- Phân tích chính: 10 hạt giống. Hiệu cặp theo hạt giống (FL trừ trung bình 5 ngân hàng), CI t 95 % (9 bậc tự do), p hai phía, Holm qua 3 mức α trong mỗi so sánh.
- Phân tích lặp lại: riêng hạt giống 5–9, cùng cách tính. Đây là phần duy nhất chưa ai nhìn thấy khi viết quy tắc.
- So sánh: {FedAvg, FedProx} trừ {MLP cục bộ, XGBoost cục bộ}, và FedProx trừ FedAvg.
- Có ý nghĩa thống kê khi p Holm < 0,05 ở phân tích chính. Nếu phân tích lặp lại cho hiệu trái dấu thì phải nêu rõ và không coi là đã chứng minh.

## C. Đối chứng dương cho E4 bằng canary

- Ở mỗi ngân hàng, chọn ngẫu nhiên 200 giao dịch hợp lệ trong train, lật nhãn thành gian lận. Chia ngẫu nhiên: 100 giữ trong train (thành viên), 100 loại khỏi train (không thành viên). Kẻ tấn công chấm cả hai nửa với nhãn đã lật, dùng đúng tấn công loss của E4 trên mô hình cuối. Gộp 5 ngân hàng: 500 mẫu mỗi bên.
- α = 1, min20, cấu hình E3 v2 (300 vòng, C = 3, lr = 1e-3, batch 512, δ = 1e-6).
- Chạy thử trên hạt giống 97, không DP, theo thứ tự số epoch cục bộ E = 1 rồi E = 5. Dùng E nhỏ nhất đạt AUC gộp ≥ 0,60. Nếu không mức nào đạt thì đối chứng thất bại và phải báo như vậy.
- Lưới chính, hạt giống 0–4: không DP, clip-only, ε = 8, ε = 2, đều với E đã chọn.
- Câu hỏi 1: tấn công có phát hiện được rò rỉ khi không DP không (CI t 95 % của AUC nằm trên 0,5).
- Câu hỏi 2: DP có làm giảm AUC không (hiệu cặp theo hạt giống so với không DP, p Holm qua ba mức clip-only, 8, 2).
- Kiểm tra cận DP bằng Clopper–Pearson như E4.
- Phạm vi: canary là mẫu khó cố ý tạo ra. Kết quả cho biết tấn công và DP có hoạt động hay không; nó không đo mức rò rỉ của giao dịch thật. AUPRC của các mô hình có canary không dùng để so chất lượng.
