# Hạn chế cần nêu trong bài

## Differential privacy
- **Ngưỡng phân loại (tối đa F1) chọn trên val** của chính ngân hàng (local-only) hoặc val gộp (tập trung, FL). Đây là quyết định hậu xử lý có dùng dữ liệu riêng tư và nằm **ngoài ngân sách DP**. Nó ảnh hưởng F1, precision, recall; không ảnh hưởng AUPRC và ROC-AUC.
- `best_round` và `val_auprc` cũng tính từ val gộp. Hai cột này chỉ để tham khảo; mọi lần chạy FL báo cáo mô hình ở vòng cuối.
- Tiền xử lý chính (`preprocessing: fixed`) không dùng thống kê nào của dữ liệu. Chế độ `standard` (mean/std) chỉ để đối chiếu, không dùng cho lần chạy DP.
- Số vòng, lr, epoch cục bộ được chốt từ các lần chạy trước trên cùng bộ dữ liệu; việc chọn siêu tham số này không tính vào ngân sách DP.
- Nhiễu DP sinh từ bộ sinh số giả ngẫu nhiên có seed (Opacus `secure_mode=False`) để tái lập được kết quả; một hệ thống triển khai thật cần bộ sinh an toàn mật mã.
- Epsilon báo cáo theo accountant RDP (cận trên). Accountant PRV cho số thấp hơn khoảng 7–8 % với cùng sigma (`src/check_dp.py`).

## Đánh giá
- Test toàn cục chỉ có 95 ca gian lận và cố định cho mọi seed. Độ lệch chuẩn qua seed phản ánh phép chia ngân hàng, khởi tạo và thứ tự batch, **không** phản ánh sai số do chọn tập test.
- AUPRC theo ngân hàng là số phụ: nhiều ngân hàng chỉ có vài ca gian lận trong test. Khoảng tin cậy 95% dùng bootstrap percentile phân tầng theo nhãn (giữ nguyên số ca gian lận), nên có thể hẹp hơn thực tế. Với 1 ca gian lận, khoảng này gần như vô nghĩa. Luôn đọc kèm `n_fraud_test`.
- Ngân hàng không có gian lận trong test có AUPRC = NaN. Ngân hàng không có gian lận trong train, ở local-only, trả điểm số hằng (AUPRC bằng tỉ lệ gian lận).
- MLP tập trung bản chính **dừng sớm** theo val gộp (patience 5, tối đa 30 epoch), giống MLP local-only; FedAvg/FedProx train đủ 100 vòng và lấy mô hình cuối, không dùng val để chọn. Bản MLP tập trung đủ 100 epoch, lấy epoch cuối, nằm ở phụ lục (`results/e1_central_mlp_appendix.csv`). Vì vậy quy trình chọn mô hình của baseline và FL không hoàn toàn giống nhau.
- Baseline tập trung được gộp qua 3 alpha (15 lần chạy mỗi variant, `results/e1_central_pooled.csv`), vì về lý thuyết nó không phụ thuộc alpha.
