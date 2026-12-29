# Quy tắc cho các thí nghiệm bổ sung, phần D–G (viết trước khi chạy, 28/12/2026)

Tiếp theo `docs/EXT_PROTOCOL.md` (phần A–C). Mọi kết quả đều được báo, kể cả khi làm yếu kết luận đang có. File này không sửa sau khi có kết quả; điểm lệch ghi ở `docs/EXT_REPORT.md`.

Đã biết trước khi viết: mọi kết quả E1–E6 và Sparkov (E1, E3), trong đó có XGBoost gộp dữ liệu và XGBoost cục bộ; μ chọn lại ở phần A vẫn là 0,01. Chưa xem kết quả phần B và C.

## D. LiRA với shadow model (bổ sung cho E4)

- ULB, α = 1, min20, FedAvg không DP, 300 vòng (cấu hình "off300" của E3 v2). Hạt giống 0–4 cho 5 cách chia dữ liệu.
- Mỗi cách chia: 32 mô hình theo 16 cặp bù nhau. Mỗi mẫu train của mỗi ngân hàng nằm trong đúng 16 mô hình. Khởi tạo và thứ tự batch khác nhau giữa 32 mô hình.
- Lần lượt lấy từng mô hình làm mục tiêu, 31 mô hình còn lại làm shadow. Điểm: tỉ số log-hợp lý Gauss trên margin (logit có dấu), trung bình theo từng mẫu, phương sai chung theo nhãn (bản "global variance" của Carlini và cộng sự 2022 cho ít shadow).
- Đối chiếu với tấn công loss của E4 trên cùng mục tiêu. Nhóm: gian lận, hợp lệ. Chỉ số: AUC, TPR ở FPR 1 % và 0,1 %.
- Đơn vị thống kê là cách chia dữ liệu (n = 5): lấy trung bình 32 mục tiêu rồi tính CI t 95 %. Có rò rỉ khi p Holm (qua 2 nhóm) của AUC so với 0,5 nhỏ hơn 0,05 và AUC > 0,5.
- Phần DP chỉ mô tả, không kiểm định: ε = 8 (cấu hình E3 v2), một cách chia (hạt giống 0), cùng 32 mặt nạ.
- Giới hạn biết trước: mô hình mục tiêu train trên một nửa dữ liệu, kẻ tấn công biết phân phối và cấu hình train.

## E. Chi phí nghiệp vụ

- Chi phí một ngân hàng = tổng số tiền gian lận bị bỏ sót + c × số cảnh báo (đúng và sai), theo ma trận chi phí của Bahnsen và cộng sự (2013).
- c chính = 2,50 (giá trị chính của Bahnsen và cộng sự 2013). Độ nhạy: 1 và 5 (cùng bài), 10 (ví dụ của Höppner và cộng sự 2020). Đơn vị theo tiền của bộ dữ liệu: euro (ULB), đô la (Sparkov). Đây là chi phí lấy từ tài liệu, KHÔNG phải số đo của ngân hàng trong bài.
- Ngưỡng cảnh báo: mỗi ngân hàng tự chọn ngưỡng có chi phí nhỏ nhất trên val của mình, cho cả mô hình FL và mô hình cục bộ; hòa thì lấy ngưỡng cao hơn; được phép không cảnh báo gì. Độ nhạy: ngưỡng của mô hình FL chọn trên val gộp.
- Chấm trên test toàn cục. Chỉ số: tỉ lệ tiết kiệm = 1 − chi phí / tổng tiền gian lận.
- So sánh: {FedAvg, XGBoost liên kết} trừ {MLP cục bộ, XGBoost cục bộ}. ULB hạt giống 0–9, Sparkov 0–4 (FedAvg 300 vòng). Trung bình 5 ngân hàng theo hạt giống, CI t 95 %, Holm qua 3 mức α. Kiểm định chính chỉ ở c = 2,50.
- Mức chi phí riêng tư hòa vốn: chi phí của mô hình cục bộ trừ chi phí của FL, trên 10 000 giao dịch, cho từng mức ε của E3 v2 và E3 Sparkov (hạt giống 0–4). Đây là số tiền lớn nhất ngân hàng chấp nhận trả cho rủi ro riêng tư. Nó thay cho việc giả định k ở E6; không cho biết chi phí riêng tư thật là bao nhiêu.

## F. Sparkov đủ E2, E4, E6

- E2: chọn μ trên hạt giống 97–99, α = 0,1, min20, lưới và tiêu chí như phần A, nhưng 300 vòng (FedAvg chính của Sparkov là 300 vòng). Rồi FedProx hạt giống 0–4 ở ba mức α, và tổng hợp đều ở α = 0,1. So với FedAvg 300 vòng, MLP cục bộ 100 epoch và XGBoost cục bộ.
- E4: tấn công loss của `run_e4.py` trên checkpoint E3 Sparkov, không đổi gì.
- E6: `run_e6.py` với lợi ích của E3 Sparkov (ε ∈ {1; 2; 4; 8; ∞}), không có phần free-rider vì E5 không chạy.
- E5 trên Sparkov KHÔNG chạy: cần 480 liên minh ở 300 vòng.

## G. XGBoost liên kết

- Tổng hợp cây theo vòng (bagging): mỗi vòng, mỗi ngân hàng dựng một cây từ margin toàn cục hiện tại trên dữ liệu của mình; margin toàn cục cộng trung bình các cây, trọng số theo số mẫu train. Margin đầu = logit của tỉ lệ gian lận gộp.
- Siêu tham số lấy nguyên từ XGBoost của E1 (sâu 4, tốc độ học 0,05, lấy mẫu 0,8 / 0,8, tối đa 600 vòng, dừng sớm 50 vòng) và không tinh chỉnh. Dừng sớm theo AUPRC val gộp. Độ nhạy: mô hình ở vòng 600.
- ULB hạt giống 0–9, Sparkov 0–4, ba mức α, min20.
- So sánh chính: XGBoost liên kết trừ XGBoost cục bộ (Holm qua 3 mức α, từng bộ dữ liệu). So sánh phụ: trừ FedAvg; trừ XGBoost gộp dữ liệu (mốc trên).
- Không có DP. Cây gửi đi có thể lộ thông tin, nên đây là so sánh về độ chính xác, không phải về riêng tư.
