# Quy tắc cho phần H: kẻ tấn công thấy quá trình học liên kết (viết trước khi chạy, 28/12/2026)

Mở rộng phần C (canary) và D (LiRA). Phần C và D giữ nguyên. File này không sửa sau khi có kết quả; điểm lệch ghi ở `docs/EXT_REPORT.md`.

Đã biết trước khi viết: chạy thử canary hạt giống 97 (tấn công loss, AUC 0,71 ở E = 1), E4 trên ULB và Sparkov, phần A và B. Chưa có chỉ số nào của LiRA hay lưới canary chính.

## Ba mức kẻ tấn công

Ký hiệu m(w; x, y) = (2y − 1)·logit, lớn khi mô hình w đoán đúng nhãn y một cách chắc chắn. w_r là mô hình toàn cục sau vòng r, w_{b,r} là mô hình ngân hàng b gửi lên ở vòng r, T là số vòng.

| Mức | Thấy gì | Điểm cho mẫu (x, y) của ngân hàng b |
|---|---|---|
| `final` (người ngoài) | chỉ w_T | m(w_T) |
| `participant` (một ngân hàng tham gia) | w_1 … w_T | trung bình m(w_r) qua các vòng |
| `server` (máy chủ tò mò, không có tổng hợp an toàn) | mọi w_r và mọi w_{b,r} | Σ_r [m(w_{b,r}) − m(w_{r−1})] |

Điểm `server` đo một mẫu được khớp thêm bao nhiêu trong lúc ngân hàng b train cục bộ. Ở bậc nhất, nó là tích vô hướng giữa bản cập nhật của b và gradient của margin tại mẫu đó. Mọi mức đều biết (x, y) và kiến trúc; không mức nào can thiệp vào quá trình train.

Mỗi mức có hai bản: điểm thô, và điểm hiệu chỉnh bằng shadow model (LiRA, công thức của phần D áp lên điểm thô).

## Đo

- **Mẫu thật** (cùng 32 mô hình × 5 cách chia của phần D, không DP): `participant` và `server`, thô và LiRA. Đánh giá trên mọi giao dịch gian lận và 6 000 giao dịch hợp lệ ngẫu nhiên mỗi ngân hàng. `final` lấy từ phần D.
  - Kiểm định chính: AUC của `server` + LiRA so với 0,5, Holm qua hai nhóm gian lận và hợp lệ, n = 5 cách chia.
- **Canary** (lưới chính của phần C, không train thêm): điểm thô của cả ba mức.
  - Kiểm định chính: tấn công `server`. (1) AUC không DP so với 0,5. (2) Hiệu AUC của clip-only, ε = 8, ε = 2 so với không DP, Holm qua ba mức. (3) Cận dưới Clopper–Pearson của ε có vượt ε đã cam kết không.
- LiRA có DP (ε = 8, một cách chia): chỉ mô tả, như phần D.

DP-SGD mức mẫu bảo vệ mọi mô hình trung gian và mọi bản cập nhật, vì accountant cộng dồn mọi bước. Vì vậy cận (ε, δ) áp dụng cho cả ba mức.

## Không làm

Kẻ tấn công chủ động (gửi mô hình độc hại), tái tạo dữ liệu từ gradient, tấn công tổng hợp an toàn.
