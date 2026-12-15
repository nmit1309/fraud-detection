# Hạn chế cần nêu trong bài

## Differential privacy
- **Ngưỡng phân loại (tối đa F1) chọn trên val** của chính ngân hàng (local-only) hoặc val gộp (tập trung, FL). Đây là quyết định hậu xử lý có dùng dữ liệu riêng tư và nằm **ngoài ngân sách DP**. Nó ảnh hưởng F1, precision, recall; không ảnh hưởng AUPRC và ROC-AUC.
- `best_round` và `val_auprc` cũng tính từ val gộp. Hai cột này chỉ để tham khảo; mọi lần chạy FL báo cáo mô hình ở vòng cuối.
- Tiền xử lý chính (`preprocessing: fixed`) không dùng thống kê nào của dữ liệu. Chế độ `standard` (mean/std) chỉ để đối chiếu, không dùng cho lần chạy DP.
- Số vòng, lr, epoch cục bộ được chốt từ các lần chạy trước trên cùng bộ dữ liệu; việc chọn siêu tham số này không tính vào ngân sách DP.
- **Tinh chỉnh DP (E3, bước 1) dùng dữ liệu riêng tư và nằm ngoài ngân sách ε.** C, lr và batch được chọn theo AUPRC trên val gộp ở vòng cuối, tại ε = 4, α = 1, min20, trên lưới 20 ô (`results/e3_tuning.csv`, giữ đủ mọi dòng, kể cả batch 2048). Phần này dùng **seed 99**, tách khỏi các seed đánh giá 0–4: phép chia Dirichlet và khởi tạo đều khác, và test toàn cục không được dùng để chọn.
- **Batch 2048 bị loại vì không khả thi**, không phải vì kết quả. Ở α = 0,1, nhiều ngân hàng có n_i < 2048, nên q = 2048/n_i > 1. Ràng buộc này biết trước từ kích thước dữ liệu của lưới chính. Quy tắc chọn vẫn giữ nguyên là val tốt nhất ở ε = 4, chỉ áp lên tập cấu hình khả thi (batch 512). Kết quả: C = 1, lr = 1e-3, batch = 512, val 0,8292. Ô thắng tuyệt đối (C = 3, batch 2048) đạt val 0,8311.
- **Kết quả ở ε = 1 KHÔNG được dùng để chọn.** Lần chạy ε = 1 trên seed 99 chỉ để kiểm tra cấu hình đã chọn không sụp. Trên seed này, C = 3 cho AUPRC test 0,67, còn C = 1 cho 0,63; một cấu hình duy nhất cho mọi ε nên có thể không tối ưu ở ε nhỏ. Độ nhạy theo C nằm ở phụ lục E3 (C = 3, α = 1, seed 0–4).
- **δ = 1e-6 ở lưới chính, 1e-5 ở phần tinh chỉnh.** Ở α = 0,1 có ngân hàng với n_i đến 147 873, nên δ = 1e-5 không còn nhỏ hơn 1/n_i. Lưới chính và phân tích độ nhạy dùng δ = 1e-6 cho mọi ngân hàng. Phần tinh chỉnh (α = 1, seed 99, mọi n_i ≤ 84 928) đã chạy với δ = 1e-5 và không chạy lại; C, lr, batch được giữ nguyên. Với cùng ε, δ nhỏ hơn đòi σ lớn hơn một chút.
- **Số vòng (100) không tinh chỉnh cho DP.** Ở ε nhỏ, các lần chạy DP đi qua một pha dài AUPRC ≈ 0,001 rồi mới tăng, và nhiều lần còn đang tăng ở vòng 100; 18/70 lần chạy E3 bị đánh dấu sụp vì chưa thoát pha này. Tăng số vòng ở cùng ε không miễn phí (σ phải tăng theo), nên đây là một chiều tinh chỉnh còn bỏ ngỏ, không phải lỗi.
- **So sánh với MLP local không cùng mức riêng tư.** MLP local không có DP; câu hỏi của E3 là tham gia FL có DP có còn đáng hơn tự train không, không phải so hai mô hình cùng ε.
- Với C nhỏ, gần như mọi gradient của mẫu gian lận đều bị cắt (vòng cuối: 100 % ở C = 1 và C = 3), còn mẫu hợp lệ hầu như không bị cắt. Vì vậy clipping làm yếu tín hiệu của lớp thiểu số nhiều hơn hẳn lớp đa số.
- Nhiễu DP sinh từ bộ sinh số giả ngẫu nhiên có seed (Opacus `secure_mode=False`) để tái lập được kết quả; một hệ thống triển khai thật cần bộ sinh an toàn mật mã.
- Epsilon báo cáo theo accountant RDP (cận trên). Accountant PRV cho số thấp hơn khoảng 7–8 % với cùng sigma (`src/check_dp.py`).

## Đánh giá
- Test toàn cục chỉ có 95 ca gian lận và cố định cho mọi seed. Độ lệch chuẩn qua seed phản ánh phép chia ngân hàng, khởi tạo và thứ tự batch, **không** phản ánh sai số do chọn tập test.
- AUPRC theo ngân hàng là số phụ: nhiều ngân hàng chỉ có vài ca gian lận trong test. Khoảng tin cậy 95% dùng bootstrap percentile phân tầng theo nhãn (giữ nguyên số ca gian lận), nên có thể hẹp hơn thực tế. Với 1 ca gian lận, khoảng này gần như vô nghĩa. Luôn đọc kèm `n_fraud_test`.
- Ngân hàng không có gian lận trong test có AUPRC = NaN. Ngân hàng không có gian lận trong train, ở local-only, trả điểm số hằng (AUPRC bằng tỉ lệ gian lận).
- MLP tập trung bản chính **dừng sớm** theo val gộp (patience 5, tối đa 30 epoch), giống MLP local-only; FedAvg/FedProx train đủ 100 vòng và lấy mô hình cuối, không dùng val để chọn. Bản MLP tập trung đủ 100 epoch, lấy epoch cuối, nằm ở phụ lục (`results/e1_central_mlp_appendix.csv`). Vì vậy quy trình chọn mô hình của baseline và FL không hoàn toàn giống nhau.
- Baseline tập trung được gộp qua 3 alpha (15 lần chạy mỗi variant, `results/e1_central_pooled.csv`), vì về lý thuyết nó không phụ thuộc alpha.
