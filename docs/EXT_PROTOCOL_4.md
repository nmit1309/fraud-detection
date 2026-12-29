# Quy tắc đợt 4: cải thiện độ chính xác khi có DP (phần I, J)

Viết ngày 29/12/2026, **trước khi chạy**. Không sửa sau khi có kết quả; điểm lệch ghi ở `docs/EXT_REPORT.md`. Hạn nộp 31/12/2026, nên đợt này có điểm dừng sớm và hạn giờ. Nếu không qua điểm dừng, bài **giữ nguyên số E3 v2**.

## Đã biết trước khi viết

- Toàn bộ kết quả E3 v2 trên test (hạt giống 0–4) và kết quả tinh chỉnh v2 (hạt giống 97–99). Đợt này vì vậy là cải tiến sau khi đã thấy v2, không phải thử nghiệm mù.
- Phép tính nhiễu bằng công thức (accountant RDP, không dùng dữ liệu): với cùng ε, tỉ lệ q·n·√T/σ gần như không đổi theo batch và số vòng. 100 vòng với q = 0,1 đạt 97–119 % mức của v2. Vì vậy **không kỳ vọng lợi ích lớn từ batch**; lợi ích chính của batch lớn là chạy nhanh hơn.
- Đã đo thời gian vài bước train (hạt giống 97, 3 vòng, cấu hình v2) và không xem chỉ số chất lượng nào.

## Ý tưởng

1. **Batch theo tỉ lệ:** mỗi ngân hàng lấy mẫu Poisson với cùng q = 0,1 thay vì batch 512. Mỗi vòng 10 bước, 100 vòng, tức T = 1 000 bước ở mọi ngân hàng.
2. **Bộ tối ưu và tốc độ học:** chọn lại, vì số bước giảm và Adam khuếch đại nhiễu khi gradient nhỏ.
3. **Trung bình mô hình:** mô hình cuối là trung bình tham số của mô hình toàn cục ở 25 vòng cuối. Đây là hậu xử lý nên không tốn thêm ε. Vẫn là một mô hình duy nhất ở cuối quá trình train, không chọn vòng theo val.

Giữ nguyên: DP mức mẫu, RDP cộng dồn, δ = 1e-6, C = 3, kiến trúc MLP, FedAvg theo số mẫu, 1 epoch cục bộ.

## I. Độ chính xác

**I1. Tinh chỉnh.** Đúng ô tinh chỉnh của v2: ULB, min20, α = 1, ε = 2, hạt giống 97, 98, 99. Ứng viên: Adam với lr ∈ {0,001; 0,003; 0,01}, SGD với lr ∈ {0,3; 1; 3}; mỗi ứng viên có hai bản, mô hình vòng cuối và mô hình trung bình. Tổng 18 lần chạy, 12 ứng viên. Tiêu chí: AUPRC **val gộp**, trung bình 3 hạt giống; hoà thì lấy ứng viên đứng trước theo thứ tự trên, vòng cuối trước trung bình.

**Điểm dừng 1.** Chỉ chạy tiếp nếu ứng viên tốt nhất đạt val ≥ 0,764, tức hơn v2 (0,754) ít nhất 0,01, và không hạt giống nào sụp (val ≤ 2 lần tỉ lệ gian lận của val). Không đạt thì dừng cả đợt, báo cáo kết quả tinh chỉnh, giữ v2.

**I2. Đánh giá.** Cấu hình đã chọn (gọi là v3), ε ∈ {8, 4, 2}, α ∈ {1; 0,1}, hạt giống 0–9: 60 lần chạy. Không chạy ε ≤ 1.

- Kiểm định chính 1: v3 − v2, ghép cặp theo hạt giống 0–4, Holm qua 6 ô (ε, α).
- Kiểm định chính 2: v3 − MLP local 100 epoch, hạt giống 0–9, Holm qua 6 ô.
- Phụ: v3 − XGBoost local (Holm qua 6 ô); kiểm định 2 chỉ trên hạt giống 5–9, vốn chưa từng dùng cho DP; số lần sụp.
- CI t 95 %, p hai phía, đơn vị là hạt giống.

**Cách viết trong bài.** Chỉ gọi v3 là "tốt hơn v2" ở ô có p Holm < 0,05. Mọi ô đều được báo cáo, kể cả ô v3 kém hơn. E4, E6, canary và phần chi phí dùng mô hình v2, nên **v2 vẫn là bản chính của bài**; v3 là phân tích bổ sung.

## J. LiRA có DP trên nhiều cách chia

**Điểm dừng 2.** Chỉ chạy nếu ở α = 1, ε = 8, AUPRC trung bình của v3 (hạt giống 0–4) không thấp hơn v2 quá 0,01, và ước tính xong trước 09:00 ngày 30/12/2026.

- Cấu hình v3, ε = 8, α = 1, 32 mô hình × 5 cách chia (hạt giống 0–4), cùng mặt nạ với phần D.
- Kiểm định chính: hiệu AUC so với không DP (phần D) trên **giao dịch gian lận**, ghép cặp theo cách chia (n = 5), cho hai tấn công: LiRA trên mô hình cuối và máy chủ + LiRA. Holm qua hai tấn công.
- Phụ: cùng phép so trên giao dịch hợp lệ; AUC so với 0,5.
- Giới hạn biết trước: phần D train 300 vòng, v3 train 100 vòng. Hiệu này trả lời "cấu hình có DP rò rỉ ít hơn cấu hình không DP của bài hay không", **không tách được** tác dụng của nhiễu với tác dụng của train ngắn hơn.

## Giảm tải máy

Tối đa 8 tiến trình, mỗi tiến trình một luồng, ưu tiên thấp. Máy không có GPU CUDA nên chỉ dùng CPU. Lần chạy đã xong thì bỏ qua khi chạy lại. Không train lại v2, mốc local hay mô hình không DP: tất cả lấy từ CSV và checkpoint có sẵn.

## Không làm trong đợt này

Tổng hợp theo mức nhiễu (khi mọi ngân hàng cùng q và cùng σ, trọng số theo số mẫu đã xét sẵn mức nhiễu), đổi kiến trúc, bộ kế toán PRV, secure aggregation, Sparkov.
