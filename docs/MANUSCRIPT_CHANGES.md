# Thay đổi trong bản thảo (cập nhật 30/12/2026)

File đã sửa: `Ban-thao-bai-bao-den-31.12-5-1.docx`, bằng Track Changes, tác giả “Claude”. Bản trước khi sửa: `Ban-thao-bai-bao-den-31.12-5-1.goc.docx`.

Có 325 thay đổi. Lý do chung: mốc “tự train” cũ (MLP dừng sớm) có 5 ô sụp về AUPRC gần 0 nên làm lợi ích của FL trông lớn hơn thực tế. Mốc mới là MLP cục bộ 100 epoch cố định, kèm XGBoost cục bộ. Mọi số mới được script đọc từ CSV trong `results/`.

## 1. Kết luận thay đổi

**Mới ngày 30/12 (vòng lặp tham gia với DP v3, theo đề nghị của Hùng):** thêm 3 thay đổi, ngoài 325 thay đổi ở trên; trong Word, ba chỗ xoá mang ngày 30/12/2026, còn chữ mới được Word gộp vào đoạn chèn ngày 28/12 nằm kề. Nguồn: `docs/E6_LOOP_V3_REPORT.md` và `results/e6_loop_v3_summary.csv`, hiện ở nhánh `feat/e6-loop-v3`. Đây là phân tích bổ sung, làm sau khi đã thấy kết quả v2; v2 vẫn là bản chính.

| Mục | Cũ | Mới |
|---|---|---|
| 7.4 | Cấu hình v3 (mục 6.4) giữ AUPRC ổn định hơn ở α = 0,1 nhưng chưa được chạy qua vòng lặp, nên kết luận ở α = 0,1 chỉ gắn với v2. | Phân tích bổ sung với cấu hình v3 (mục 6.4; chỉ chạy ε = 8, 4 và 2) cho kết quả gần giống ở α = 0,1: khi k = 0, liên minh tan rã ở cả 15 cặp (hạt giống, ε) của hạt giống 0–4 và ở 13/15 cặp của năm hạt giống mới (5–9). |
| 8.2 | […] không phụ thuộc vào dạng c(ε); nó phụ thuộc vào cấu hình DP, và chưa được kiểm tra với v3. | […] không phụ thuộc vào dạng c(ε). Với cấu hình v3, liên minh cũng tan rã ở 28/30 cặp (hạt giống, ε). |
| 9.6 | (3) chạy lại vòng lặp tham gia với cấu hình DP v3, tinh chỉnh DP riêng cho Sparkov và chạy E5 trên bộ này | (3) tinh chỉnh DP riêng cho Sparkov và chạy E5 trên bộ này |

**Mới ngày 29/12 (thí nghiệm bổ sung, chi tiết trong `docs/EXT_REPORT.md`):**

- **So sánh không DP trên ULB nay dùng 10 hạt giống.** FedAvg − MLP cục bộ: +0,062 / +0,055 / +0,048 ở α = 100 / 1 / 0,1, có ý nghĩa ở cả ba mức. FedAvg − XGBoost cục bộ: +0,022 / +0,024 / +0,080, p Holm 0,026 / 0,091 / 0,012. Riêng 5 hạt giống mới không có ý nghĩa ở mức nào khi so với XGBoost cục bộ, và lợi thế này không lặp lại trên Sparkov.
- **FedProx:** μ = 0,01 được chọn lại trên hạt giống tách riêng. FedProx hơn FedAvg có ý nghĩa ở α = 1, và hơn XGBoost cục bộ ở cả ba mức trên ULB, không phải trên Sparkov.
- **Rò rỉ thành viên:** LiRA phát hiện được rò rỉ trên mô hình không DP (mục 7.5.1). Câu “không phát hiện rò rỉ” chỉ còn áp cho tấn công loss trên mô hình cuối.
- **DP trên canary:** ε = 8 và ε = 2 giảm AUC có ý nghĩa với tấn công trên mô hình toàn cục; với tấn công của máy chủ thì chưa (p Holm 0,052). Trên giao dịch gian lận thật (5 cách chia, cấu hình DP v3), ε = 8 làm yếu LiRA trên mô hình cuối (0,590 → 0,531, p Holm 0,002) nhưng không làm yếu máy chủ + LiRA (0,578 → 0,577, p Holm 0,825).
- **XGBoost liên kết** (mục 7.7) hơn FedAvg ở mọi α của cả hai bộ dữ liệu, không có DP.
- **Chi phí nghiệp vụ** (mục 7.8): trên ULB không phát hiện được khác biệt có ý nghĩa.

- **Vòng lặp tham gia của Hùng** (mục 7.4, Hình 13): khi ngân hàng được phép rời đi, liên minh tan rã từ k = 0,1 ở cả ba mức α. Có DP (v2) thì ở α = 0,1 tan rã ngay cả khi k = 0. Câu cũ “chưa mô phỏng việc rời đi” đã bỏ. Đã đối chiếu độc lập 90/90 ô.
- **Tinh chỉnh lại DP (v3, mục 6.4)** là phân tích bổ sung; v2 vẫn là bản chính. v3 không hơn v2 hay MLP cục bộ có ý nghĩa, và kém XGBoost cục bộ có ý nghĩa ở α = 1.
- **Danh sách của Hùng** (`docs/MANUSCRIPT_FIXES.md`): đã sửa nốt ký hiệu K/k, tỉ lệ Shapley 87,5–90,4 %, sai số Monte Carlo 61 %, và câu về c(ε) ở mục 8.2. Phần 5 (nhắc tới hình) và phần 6 (bỏ ghi chú nội bộ, tên thành viên) **chưa làm** trong bản Word: phần 5 dành cho bản LaTeX, phần 6 cần làm trước khi nộp.

**Từ bản 28/12, vẫn giữ:**

- **5 hạt giống ban đầu, FedAvg và MLP cục bộ (ULB):** +0,062 / +0,066 / +0,056 (bản gốc: 0,10–0,19).
- **FedAvg + DP (ULB):** không mức ε hữu hạn nào hơn MLP cục bộ có ý nghĩa. Ở α = 1, ε = 8 chỉ hòa (+0,002).
- **Sparkov, FedAvg 300 vòng trừ MLP cục bộ:** +0,230 / +0,201 / +0,043 (bản gốc: +0,280 / +0,248 / +0,100).
- **E6:** bỏ kết luận “free-rider là ngân hàng nhỏ, tự train yếu”.
- **Phương pháp (mục 4):** tiền xử lý là phép biến đổi cố định, không phải chuẩn hóa bằng mean/std gộp.


## 2. Chạy lại và đối chiếu

Chạy trong một bản sao riêng của repo (commit 6b64a73). `results/`, `figures/` và `checkpoints/` của repo không bị ghi đè.

| Phần | Cách làm | So với CSV đã commit |
|---|---|---|
| E1 ULB (tập trung, cục bộ, FedAvg) | Train lại toàn bộ, 570 mô hình | Trùng |
| MLP cục bộ 100 epoch (min20 và pure) và 300 epoch (min20) | Train lại toàn bộ, 150 + 75 mô hình | Trùng |
| Mốc cục bộ chọn theo validation (ULB) | Train lại | Trùng |
| E2 | Train lại 4 lần: FedProx μ = 0,01 và tổng hợp đều, α = 0,1, hạt giống 0–1 | Trùng cả 4 |
| E3 v2 | Train lại 3 lần DP: ε = 8 và 2 ở α = 1, ε = 8 ở α = 0,1, hạt giống 0 | Trùng cả 3 |
| E4 | Chạy lại toàn bộ tấn công trên checkpoint E3 v2 có sẵn | Trùng |
| E5 | Train lại toàn bộ 480 liên minh | Trùng |
| E6 | Tính lại toàn bộ, 6 mốc cục bộ | Trùng |
| Bảng và hình E2, E3, Sparkov | Tính lại từ CSV gốc | Trùng |

“Trùng” nghĩa là mọi cột số lệch dưới 1,1e-7. File `e1_per_bank.csv` do mã hiện tại ghi có thêm 5 cột về DP; các cột cũ trùng. Bộ test: 69/69 đạt ngày 28/12; 201/201 ngày 29/12, sau khi merge phần của Hùng và thêm phần bổ sung vào `paper/`.

**Không train lại:** các lần chạy E2 và E3 ULB còn lại, và toàn bộ Sparkov. Số của các phần này được tính lại từ CSV gốc.

**XGBoost nhạy với số luồng.** Lần chạy đầu, biến môi trường `OMP_NUM_THREADS=1` ép XGBoost xuống 1 luồng, trong khi `configs/e1.yaml` quy định `n_jobs: 2`, nên kết quả lệch. Chạy lại đúng 2 luồng thì trùng. Ở bản min20, trung bình XGBoost cục bộ đổi 0,005–0,014 AUPRC giữa hai cách, một ngân hàng riêng lẻ lệch tới 0,33. Kết luận không đổi: với 1 luồng, FedAvg trừ XGBoost cục bộ có p Holm 0,406 / 0,479 / 0,060 ở α = 100 / 1 / 0,1.

**Hình.** 12 hình mới được chèn (Hình 1–10 và 12, Hình 7 gồm 7a và 7b). Hình 11a–d tạo lại giống từng pixel nên giữ nguyên. Vài hình trong bài được chỉnh trình bày so với `figures/`, dữ liệu không đổi: hình ε – AUPRC của E3 dời nhãn và chú giải ra ngoài khung, bỏ tiền tố tên thí nghiệm ở tiêu đề; hai hình E4 bỏ chữ “Hình 1/2” trong tiêu đề vì trùng số hình của bài. Mã vẽ trong repo chưa sửa.

### Điểm nhóm cần quyết định

1. **Kết luận chính của bài thay đổi.** Với 10 hạt giống, FedAvg hơn XGBoost cục bộ trên ULB ở α = 100 và 0,1, nhưng 5 hạt giống mới tự chúng chưa đủ và Sparkov không lặp lại. `CLAUDE.md` đã ghi câu đề xuất theo số 10 hạt giống; nhóm cần chốt cách viết.
2. **Hiệu FedAvg – XGBoost cục bộ ở α = 1** là +0,02847, làm tròn thành +0,028. `CLAUDE.md` đã được Hùng sửa cho khớp.
3. **Phần E6 (mục 7.3–7.4.1)** thay đổi nhiều kết luận; Hùng nên đọc lại.
4. **XGBoost liên kết hơn FedAvg.** Nhóm quyết định giữ mục 7.7 ở phần chính hay chuyển sang phụ lục; không nên bỏ, vì so sánh này được đăng ký trước khi chạy.
5. **Mục 9 (Limitations) đã viết lại.** Nhóm xác nhận thứ tự ưu tiên ở mục 9.6.
6. **Trước khi nộp:** thay hình PNG bằng PDF và thống nhất ngôn ngữ (chữ trong Hình 11a–d là tiếng Anh).


## 3. Từng thay đổi

Cột # là số thứ tự khối (đoạn hoặc bảng) trong bản gốc. Câu dài được cắt bằng […]; nội dung đầy đủ xem trong Word.


### Trang đầu

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 1 | Câu/cụm từ | cập nhật 23/12/2026 | cập nhật 29/12/2026 | – |

### 0. Tổng quan và việc cần xác nhận

Ghi rõ bản này đổi mốc tự train và thêm thí nghiệm bổ sung; sửa trạng thái Sparkov.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 3 | Câu/cụm từ | Phần nào chưa có số liệu | Bản cập nhật 28/12 đổi mốc “tự train” từ MLP cục bộ dừng sớm sang MLP cục bộ 100 epoch (lý do ở mục 7.1) và tính lại mọi bảng, hình so với tự train. Bản 29/12 thêm các thí nghiệm bổ sung: 10 hạt giống, tấn công LiRA và canary, XGBoost liên kết, chi phí nghiệp […] | LIMITATIONS.md |
| 6 | Câu/cụm từ | (min20, hạt giống 0–4, vòng cuối) | (min20, hạt giống 0–4, vòng cuối, mốc tự train là MLP cục bộ 100 epoch) | CLAUDE.md |

### 1.2 FL cho phát hiện gian lận

Câu cũ nói FL “vượt xa” mô hình cục bộ; số liệu chỉ cho thấy hơn MLP cùng kiến trúc.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 11 | Câu/cụm từ | Xu hướng này (FL gần mức tập trung, vượt xa mô hình cục bộ) cũng là điều chúng tôi quan sát ở E1–E2, dù khác dữ liệu và chỉ số. | Ở E1–E2 chúng tôi chỉ thấy một phần xu hướng này: ở α = 100 FedAvg ngang mức MLP tập trung, và FedAvg hơn MLP cục bộ cùng kiến trúc, nhưng so với XGBoost cục bộ thì lợi ích phụ thuộc mức α và không lặp lại trên bộ dữ liệu thứ hai; dữ liệu và chỉ số cũng khác. | results/fl_vs_local.csv |

### 2. Introduction (bản nháp 2)

Các hiệu 0,10–0,19 (ULB) và +0,28/+0,25 (Sparkov) tính trên mốc dừng sớm đã bỏ; thêm so sánh với XGBoost cục bộ.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 24 | Câu/cụm từ | Kết quả cho thấy hợp tác có ích ở mọi mức non-IID: FedAvg với MLP hơn mô hình cục bộ từ 0,10 đến 0,19 AUPRC khi α giảm từ 100 xuống 0,1, và ở α = 100 ngang với […] | Với 10 hạt giống, FedAvg hơn MLP cùng kiến trúc mà mỗi ngân hàng tự huấn luyện +0,062, +0,055 và +0,048 AUPRC ở α = 100, 1 và 0,1, đều có ý nghĩa thống kê. So với XGBoost cục bộ, mức chênh là +0,022, +0,024 và +0,080, có ý nghĩa ở α = 100 và 0,1 nhưng không ở […] | results/fl_vs_local.csv |
| 24 | Câu/cụm từ | FedProx chưa cho thấy cải thiện có ý nghĩa thống kê so với FedAvg. | FedProx hơn FedAvg có ý nghĩa thống kê ở α = 1 (+0,031), chưa có ý nghĩa ở hai mức còn lại. | results/ext_fl_vs_local.csv |
| 24 | Câu/cụm từ | tấn công suy đoán thành viên dựa trên loss không phát hiện được rò rỉ có ý nghĩa thống kê, ngay cả khi không có DP (AUC 0,498–0,501 trên giao dịch hợp lệ); mẫu […] | tấn công dựa trên loss lên mô hình cuối không phát hiện được rò rỉ có ý nghĩa thống kê, nhưng tấn công mạnh hơn (LiRA với shadow model) thì có khi không dùng DP: AUC 0,590 trên giao dịch gian lận và 0,519 trên giao dịch hợp lệ. Trên các mẫu canary cài sẵn, DP […] | results/ext3_dp_lira_summary.csv, results/ext2_lira_summary.csv, results/ext_canary_attacks_summary.csv |
| 24 | Câu/cụm từ | lợi ích của FL so với tự train lặp lại ở α = 100 và 1 (+0,28 và +0,25 AUPRC với FedAvg 300 vòng, khoảng tin cậy 95 % nằm trên 0), còn với ε hữu hạn | lợi ích của FL so với MLP tự train lặp lại ở α = 100 và 1 (+0,230 và +0,201 AUPRC với FedAvg 300 vòng, khoảng tin cậy 95 % nằm trên 0), nhưng cũng không chứng minh được lợi thế so với XGBoost cục bộ; với ε hữu hạn | results/fl_vs_local.csv |
| 26 | Câu/cụm từ | FedAvg hơn mô hình cục bộ 0,10–0,19 AUPRC ở cả ba mức, còn cải thiện của FedProx chưa có ý nghĩa thống kê. | Trên ULB với 10 hạt giống, FedAvg hơn MLP cục bộ cùng kiến trúc 0,048–0,062 AUPRC ở cả ba mức α, và hơn XGBoost cục bộ ở α = 100 và 0,1. FedProx hơn FedAvg có ý nghĩa ở α = 1. Chúng tôi cũng so với XGBoost liên kết, mô hình không DP tốt nhất trong các cách […] | results/ext_fl_vs_local.csv, results/ext2_fedxgb_compare.csv |
| 27 | Câu/cụm từ | và tấn công dựa trên loss không phát hiện được rò rỉ có ý nghĩa thống kê. | tấn công dựa trên loss không phát hiện được rò rỉ, nhưng LiRA phát hiện được khi không có DP, và ε = 8 làm giảm rò rỉ trước kẻ tấn công chỉ thấy mô hình cuối nhưng chưa thấy tác dụng trước máy chủ. | results/ext3_dp_lira_summary.csv, results/ext2_lira_summary.csv, results/ext_canary_attacks_summary.csv |

### 3.1 Bài toán

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 40 | Câu/cụm từ | Mọi thí nghiệm lặp lại với 5 hạt giống (0–4) | Mọi thí nghiệm lặp lại với 5 hạt giống (0–4), riêng các so sánh không DP với mô hình cục bộ trên ULB dùng 10 hạt giống (mục 6.2), | – |

### 3.2 Threat model

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 42 | Câu/cụm từ | phép đo thực nghiệm ở E4 chỉ mô phỏng (a), không có shadow model và không có cập nhật từng vòng. | E4 mô phỏng (a) bằng tấn công loss; mục 7.5.1 bổ sung LiRA với shadow model và mô phỏng cả (b). | docs/EXT_PROTOCOL_3.md |

### 4. Method: Học liên kết (FL)

Bài mô tả chuẩn hóa bằng mean/std gộp từ các ngân hàng; mã (src/data.py) dùng phép biến đổi cố định.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 52 | Câu/cụm từ | μ = 1 làm mô hình sụp. | μ = 1 làm mô hình sụp. Vì hạt giống 0 cũng là hạt giống đánh giá, chúng tôi chọn lại μ trên hạt giống 97–99 theo quy tắc ghi trước; kết quả vẫn là μ = 0,01. | results/ext_mu_tune.csv |

### 2. Introduction (bản nháp 2)

Các hiệu 0,10–0,19 (ULB) và +0,28/+0,25 (Sparkov) tính trên mốc dừng sớm đã bỏ; thêm so sánh với XGBoost cục bộ.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 28 | Câu/cụm từ | Theo mô hình chi phí giả định, ngân hàng đóng góp nhiều nhưng được lợi ít là nhóm ít muốn ở lại nhất (mục 7.4.1, kết quả mang tính mô tả). | Theo mô hình chi phí giả định, DP chỉ được chọn khi chi phí riêng tư đủ lớn (k ≥ 0,1), và số cặp (ngân hàng, hạt giống) được lợi khi không DP thay đổi từ 10 đến 23 trên 25 tùy mô hình cục bộ dùng làm mốc (mục 7.4, kết quả mang tính mô tả). Khi ngân hàng hết […] | results/e6_baseline_sensitivity.csv |
| 29 | Câu/cụm từ | lợi ích của FL so với tự train lặp lại ở α = 100 và 1 (FedAvg 300 vòng: +0,28 và +0,25 AUPRC) nhưng không có ý nghĩa thống kê ở α = 0,1. | lợi ích của FL so với MLP tự train lặp lại ở α = 100 và 1 (FedAvg 300 vòng: +0,230 và +0,201 AUPRC) nhưng không có ý nghĩa thống kê ở α = 0,1; so với XGBoost cục bộ thì chưa chứng minh được lợi thế ở mức α nào. | results/fl_vs_local.csv |

### 4. Method: Học liên kết (FL)

Bài mô tả chuẩn hóa bằng mean/std gộp từ các ngân hàng; mã (src/data.py) dùng phép biến đổi cố định.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 50 | Câu/cụm từ | Chuẩn hóa đặc trưng không cần gộp dữ liệu. | Tiền xử lý không dùng thống kê của dữ liệu. | src/data.py, hàm features (preprocessing: fixed) |
| 50 | Câu/cụm từ | Trung bình và độ lệch chuẩn toàn cục được tính từ ba đại lượng thống kê mỗi ngân hàng gửi lên (số mẫu, tổng, tổng bình phương). Kết quả trùng với việc fit bộ […] | Mọi ngân hàng dùng cùng một phép biến đổi cố định theo từng dòng: Amount thành log1p(Amount)/10, Time thành (Time mod 86 400)/86 400 (vị trí trong ngày); 28 thành phần PCA V1–V28 giữ nguyên. Không có trung bình hay độ lệch chuẩn nào được tính từ dữ liệu, nên […] | src/data.py, hàm features (preprocessing: fixed) |

### 3.1 Bài toán

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 34 | Câu/cụm từ | với mỗi lớp k, tỉ lệ p_k ~ | với mỗi lớp y, tỉ lệ p_y ~ | Tránh trùng với k là chi phí riêng tư ở mục 7.4 |

### 3.2 Threat model

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 45 | Câu/cụm từ | trung bình của K bản cập nhật; với K = 5 | trung bình của N bản cập nhật; với N = 5 | Thống nhất ký hiệu với mục 3.1 |

### 4. Method: Học liên kết (FL)

Bài mô tả chuẩn hóa bằng mean/std gộp từ các ngân hàng; mã (src/data.py) dùng phép biến đổi cố định.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 52 | Câu/cụm từ | trọng số 1/K thay cho | trọng số 1/N thay cho | Thống nhất ký hiệu với mục 3.1 |

### 6.3 Chẩn đoán: độ lệch client và hiện tượng sụp ở dữ liệu pure

Các điểm gain_global âm thay đổi theo mốc mới.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 79 | Câu/cụm từ | (trọng số 1/K) | (trọng số 1/N) | Thống nhất ký hiệu với mục 3.1 |

### 6.4 E3: FedAvg với DP-SGD mức mẫu

Đổi mốc; ε = 8 ở α = 1 chỉ còn hòa; ô chưa hội tụ không gọi là “cận dưới”.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 95 | Câu/cụm từ | Bài nên báo cáo bản v2 là chính và nói rõ đã có hai lần tinh chỉnh. | Bản v2 (300 vòng, C = 3) là bản chính của bài. DP đã được tinh chỉnh ba lần, lần thứ ba (v3) nêu ngay dưới đây. | – |
| 95 | Đoạn thêm mới | – | Tinh chỉnh lại DP (v3, phân tích bổ sung). Sau khi thấy kết quả v2, chúng tôi thử một cấu hình DP khác theo quy tắc ghi trước: mọi ngân hàng dùng cùng tỉ lệ lấy mẫu q = 0,1, 100 vòng, C = 3, còn bộ tối ưu và tốc độ học chọn theo validation gộp trên hạt giống […] | results/ext3_dp_compare.csv |
| 95 | Bảng thêm mới | – | Cấu hình DP v3 so với v2 và mô hình cục bộ (6 dòng) | results/ext3_dp_compare.csv |

### 6.1 E1: tập trung, cục bộ và FedAvg

Đổi mốc, thêm XGBoost cục bộ và mốc chọn theo validation.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 64 | Ô bảng (Cách học / cột 1) | Cách học (MLP) | Cách học | – |
| 64 | Ô bảng (MLP tập trung (dừng sớm) / cột 1) | Tập trung (dừng sớm) | MLP tập trung (dừng sớm) | – |
| 64 | Ô bảng (MLP cục bộ 100 epoch (TB 5 ngân hàng) / cột 1) | Cục bộ (TB 5 ngân hàng) | MLP cục bộ 100 epoch (TB 5 ngân hàng) | – |
| 64 | Ô bảng (MLP cục bộ 100 epoch (TB 5 ngân hàng) / cột 2) | 0,701 ± 0,022 | 0,744 ± 0,006 | results/e1_local_ep100_runs.csv |
| 64 | Dòng bảng thêm mới | – | Cục bộ chọn theo validation / 0,775 ± 0,017 / Mỗi ngân hàng chọn MLP hoặc XGBoost theo validation của mình | results/e1_local_best_runs.csv |
| 64 | Dòng bảng thêm mới | – | XGBoost cục bộ / 0,779 ± 0,019 / Trung bình ngân hàng trong từng hạt giống | results/e1_runs.csv |
| 66 | Câu/cụm từ | FedAvg hơn mô hình cục bộ khoảng 0,105 AUPRC, lớn hơn nhiều so với độ lệch chuẩn. | FedAvg hơn MLP cục bộ 0,062 AUPRC (CI 95 % [+0,039; +0,085], 5/5 hạt giống). So với XGBoost cục bộ, hiệu là +0,027 [−0,008; +0,063], p = 0,099, p Holm 0,197: chưa có ý nghĩa với 5 hạt giống; với 10 hạt giống thì có (+0,022 [+0,006; +0,038], p Holm 0,026, mục […] | results/fl_vs_local.csv, results/ext_fl_vs_local.csv |
| 67 | Câu/cụm từ | (0,847 ở bản 13/12) | (0,847 ± 0,006, gộp ba α) | results/e1_central_pooled.csv |

### 6.2 E2: FedAvg và FedProx theo mức non-IID

Đổi mốc; thêm bảng hiệu 10 hạt giống có CI, p Holm và phân tích lặp lại trên hạt giống 5–9.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 70 | Ô bảng (α / cột 2) | Cục bộ | MLP cục bộ (100 epoch) | – |
| 70 | Ô bảng (100 / cột 2) | 0,701 ± 0,022 | 0,744 ± 0,006 | results/e1_local_ep100_runs.csv |
| 70 | Ô bảng (100 / cột 6) | −0,001 ± 0,021 | −0,001 ± 0,020 | results/e2_fedprox.csv, results/e1_runs.csv |
| 70 | Ô bảng (1 / cột 2) | 0,674 ± 0,066 | 0,716 ± 0,020 | results/e1_local_ep100_runs.csv |
| 70 | Ô bảng (0,1 / cột 2) | 0,547 ± 0,088 | 0,685 ± 0,029 | results/e1_local_ep100_runs.csv |
| 71 | Đoạn thêm mới | – | Bảng trên là 5 hạt giống 0–4. Bảng dưới là phân tích chính cho các so sánh: 10 hạt giống, cặp theo hạt giống, CI t 95 % (9 bậc tự do), p Holm hiệu chỉnh qua ba mức α trong mỗi so sánh. Số hạt giống, cách kiểm định và μ được ghi thành quy tắc trước khi chạy […] | results/ext_fl_vs_local.csv |
| 71 | Bảng thêm mới | – | FL không DP trừ mô hình cục bộ, ULB, 10 hạt giống (15 dòng) | results/ext_fl_vs_local.csv |
| 71 | Đoạn thêm mới | – | Chúng tôi còn xét hai mốc phụ, chỉ với 5 hạt giống. “Chọn theo validation” nghĩa là mỗi ngân hàng chọn MLP 100 epoch hoặc XGBoost theo AUPRC trên validation của chính nó; mốc này kém XGBoost cục bộ ở α = 100 và 1, nên không phải mốc cục bộ mạnh nhất; so với […] | results/fl_vs_local.csv |
| 72 | Câu/cụm từ | (1) FL có ích ở mọi mức non-IID: FedAvg hơn mô hình cục bộ từ 0,10 đến 0,19 AUPRC, và lợi ích theo từng ngân hàng (gain_global) dương ở 25/25, 24/25 và 21/25 […] | (1) FedAvg cải thiện so với MLP cục bộ cùng kiến trúc ở cả ba mức α: +0,062, +0,055 và +0,048 AUPRC khi α = 100, 1 và 0,1, dương ở 50/50, 43/50 và 37/50 cặp. (2) FedAvg hơn XGBoost cục bộ ở α = 100 (p Holm 0,026) và α = 0,1 (p Holm 0,012), chưa ở α = 1 (p […] | results/fl_vs_local.csv |
| 73 | Câu/cụm từ | FedProx cao hơn FedAvg ở α = 1 (+0,024) và α = 0,1 (+0,030), nhưng chênh lệch nhỏ hơn độ lệch chuẩn của hiệu theo hạt giống; FedProx chỉ thắng 4/5 và 3/5 hạt […] | FedProx so với FedAvg. Với 10 hạt giống, FedProx cao hơn FedAvg +0,031 [+0,010; +0,052] ở α = 1 (p Holm 0,028), và năm hạt giống mới tự chúng cũng có ý nghĩa. Ở α = 0,1 hiệu là +0,038 [+0,005; +0,071] nhưng chưa có ý nghĩa sau hiệu chỉnh (p Holm 0,060); ở α = […] | results/ext_fl_vs_local.csv |
| 73 | Hình thêm mới | – | Hình 3. AUPRC trên test toàn cục của FedAvg theo vòng, ULB, trung bình ± độ lệch chuẩn qua 5 hạt giống. Trái: min20; phải: pure. | results/e1_history.csv |
| 74 | Ô bảng (0,001 / cột 2) | 0,752 / 0,697 | 0,752 / 0,696 | results/e2_fedprox_mu_sweep.csv, results/e1_history.csv |

### 6.3 Chẩn đoán: độ lệch client và hiện tượng sụp ở dữ liệu pure

Các điểm gain_global âm thay đổi theo mốc mới.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 80 | Câu/cụm từ | ngân hàng ít gian lận được lợi nhiều nhất; các điểm âm của gain_global hầu hết nằm ở α = 0,1 và thuộc ngân hàng có nhiều gian lận (177–207 ca), tự train một […] | ngân hàng ít ca gian lận có xu hướng được lợi nhiều hơn (Hình 4). Có 4 điểm gain_global âm ở α = 1 (ngân hàng có 45–128 ca gian lận trong train) và 5 điểm ở α = 0,1: 3 điểm là ngân hàng nhiều gian lận (177–207 ca), 2 điểm thuộc hạt giống 0, nơi FedAvg thấp […] | results/e2_bank_gain.csv, results/e2_bank_gain_summary.csv |
| 80 | Hình thêm mới | – | Hình 4. Lợi ích gain_global (FedAvg 100 vòng trừ MLP cục bộ 100 epoch, test toàn cục) theo số ca gian lận trong train; mỗi điểm là một cặp (ngân hàng, hạt giống). Trái: min20; phải: pure. | results/e2_bank_gain.csv |

### 6.4 E3: FedAvg với DP-SGD mức mẫu

Đổi mốc; ε = 8 ở α = 1 chỉ còn hòa; ô chưa hội tụ không gọi là “cận dưới”.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 88 | Ô bảng (α / cột 6) | Hiệu so với local (cặp) | Hiệu so với MLP cục bộ 100 epoch (cặp) | – |
| 88 | Ô bảng (1 / cột 3) | 0,766 ± 0,013 | 0,766 ± 0,012 | results/e3_v2_summary.csv |
| 88 | Ô bảng (1 / cột 6) | +0,092 | +0,049 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (1 / cột 3) | 0,757 ± 0,022 | 0,756 ± 0,022 | results/e3_v2_summary.csv |
| 88 | Ô bảng (1 / cột 6) | +0,083 | +0,040 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (1 / cột 6) | +0,045 | +0,002 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (1 / cột 6) | +0,028 | −0,015 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (1 / cột 6) | +0,009 | −0,034 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (1 / cột 6) | −0,138 | −0,181 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (1 / cột 6) | −0,582 | −0,624 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (0,1 / cột 3) | 0,742 ± 0,036 | 0,741 ± 0,036 | results/e3_v2_summary.csv |
| 88 | Ô bảng (0,1 / cột 6) | +0,194 | +0,056 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (0,1 / cột 6) | +0,175 | +0,037 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (0,1 / cột 6) | +0,047 | −0,091 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (0,1 / cột 6) | −0,032 | −0,170 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (0,1 / cột 6) | −0,330 | −0,468 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (0,1 / cột 4) | 0,111 ± 0,249 | 0,111 ± 0,248 | results/e3_v2_summary.csv |
| 88 | Ô bảng (0,1 / cột 6) | −0,429 | −0,567 | results/e3_v2_vs_local.csv |
| 88 | Ô bảng (0,1 / cột 6) | −0,546 | −0,684 | results/e3_v2_vs_local.csv |
| 90 | Câu/cụm từ | “Hiệu so với local” | “Hiệu so với MLP cục bộ 100 epoch” | – |
| 90 | Câu/cụm từ | trừ trung bình MLP local của 5 ngân hàng | trừ trung bình MLP cục bộ của 5 ngân hàng | – |
| 90 | Đoạn thêm mới | – | Bảng 3. Hiệu AUPRC của FedAvg theo từng chế độ trừ hai mốc cục bộ (ULB, min20, cặp theo 5 hạt giống; CI t 95 %, 4 bậc tự do; p Holm hiệu chỉnh qua hai mức α trong cùng một chế độ và mốc). Số ở α = 0,1 và ở ε ≤ 2 là đo trong ngân sách 300 vòng. | results/e3_v2_vs_local*.csv |
| 90 | Bảng thêm mới | – | Bảng 3 (14 dòng) | results/e3_v2_vs_local*.csv |
| 93 | Câu/cụm từ | Ở α = 1 với ε ≥ 2 và ở α = 0,1 với ε = 8, trung bình FedAvg + DP cao hơn MLP local, nhưng không có mức ε hữu hạn nào có khoảng tin cậy 95 % (t, 4 bậc tự do) […] | Ở α = 1 chỉ ε = 8 có hiệu trung bình dương so với MLP cục bộ 100 epoch, và mức này là hòa (+0,002 [−0,016; +0,020]); ở α = 0,1 mọi ε hữu hạn đều có hiệu trung bình âm. Không có mức ε hữu hạn nào có khoảng tin cậy 95 % (t, 4 bậc tự do) nằm hẳn trên 0, với MLP […] | results/e3_v2_vs_local*.csv |
| 93 | Câu/cụm từ | Với 5 hạt giống, CI rộng khoảng ±0,09 (α = 1) và ±0,15–0,25 (α = 0,1), nên cần nhiều hạt giống hơn để phân biệt mức chênh 0,03–0,05. Lưu ý MLP local không có […] | Nửa độ rộng CI khoảng ±0,02 ở α = 1 với ε ≥ 2, nhưng ±0,25–0,40 ở α = 0,1 với ε ≥ 1, nên ở α = 0,1 phần lớn là thiếu bằng chứng chứ không phải bằng chứng ngang bằng. Lưu ý MLP cục bộ không có DP, nên so sánh này hỏi “tham gia FL có DP có còn đáng hơn tự train […] | results/e3_v2_vs_local*.csv |
| 94 | Câu/cụm từ | Số liệu của các ô này là cận dưới của mức có thể đạt, và thêm vòng | Số liệu của các ô này là mức đo trong ngân sách 300 vòng, chưa phải mức tiệm cận; thêm vòng | docs/E3_REPORT.md, LIMITATIONS.md |
| 96 | Câu/cụm từ | Số hiệu so với local lấy từ report E3 (cột “Hiệu”); các giá trị CI đầy đủ nằm trong bảng của report (results/e3_v2_vs_local.csv), nếu cần đưa vào bài thì copy […] | Số hiệu, CI và số cặp lấy từ results/e3_v2_vs_local.csv (mốc MLP cục bộ 100 epoch) và results/e3_v2_vs_local_xgb_local.csv; các mốc khác nằm ở những file cùng tiền tố. Hình 1 là đường cong ε – AUPRC, Hình 2 là hệ số nhiễu σ theo kích thước ngân hàng. | – |
| 96 | Hình thêm mới | – | Hình 1. AUPRC trên test toàn cục theo ε, ULB, min20, trung bình ± độ lệch chuẩn qua 5 hạt giống. Đường chấm ngang: MLP cục bộ 100 epoch theo từng α. Kim cương đặc: không DP 100 vòng (E1); kim cương rỗng: không DP 300 vòng, cùng cấu hình với các lần chạy DP. | results/e3_v2_summary.csv |
| 96 | Hình thêm mới | – | Hình 2. Hệ số nhiễu σ của từng ngân hàng theo số mẫu train (thang log hai trục), mọi ngân hàng, hạt giống và cả hai mức α của E3. | results/e3_v2_per_bank.csv |

### 7.1 Thiết lập chung

Định nghĩa mốc và nói rõ nó được chọn sau khi thấy lỗi.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 99 | Câu/cụm từ | Hạt giống 0–4, trung bình ± độ lệch chuẩn; | Hạt giống 0–4, trung bình ± độ lệch chuẩn; các so sánh không DP trên ULB dùng hạt giống 0–9; | – |
| 99 | Đoạn thêm mới | – | Mốc “tự train”. Bản chính là MLP cục bộ 100 epoch cố định, lấy mô hình ở epoch cuối, không dùng validation, giống ngân sách của FedAvg (100 vòng × 1 epoch). Bản trước dùng dừng sớm (patience 5, tối đa 30 epoch); ở 5/50 ô min20 của α = 1 và 0,1, nó dừng sau […] | LIMITATIONS.md, results/e1_local_mlp_versions.csv |

### 7.2 Danh sách bảng và hình cần có

Cập nhật trạng thái bảng và hình.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 103 | Ô bảng (Bảng 3 / cột 2) | Hiệu so với MLP local và CI 95 % | Hiệu so với MLP cục bộ 100 epoch và XGBoost cục bộ, CI 95 % | – |
| 103 | Ô bảng (Bảng 3 / cột 3) | e3_v2_vs_local.csv | e3_v2_vs_local.csv, e3_v2_vs_local_xgb_local.csv | – |
| 103 | Ô bảng (Bảng 3 / cột 4) | Có số | Đã chèn (mục 6.4) | – |
| 103 | Ô bảng (Hình 1 / cột 4) | Có | Đã chèn (mục 6.4) | – |
| 103 | Ô bảng (Hình 2 / cột 4) | Có | Đã chèn (mục 6.4) | – |
| 103 | Ô bảng (Hình 3 / cột 4) | Có | Đã chèn (mục 6.2) | – |
| 103 | Ô bảng (Hình 4 / cột 4) | Có | Đã chèn (mục 6.3) | – |
| 103 | Ô bảng (Hình 5 / cột 4) | Có | Đã chèn (mục 7.3) | – |
| 103 | Ô bảng (Hình 6 / cột 4) | Có | Đã chèn (mục 7.4) | – |
| 103 | Ô bảng (Hình 7 / cột 4) | Có | Đã chèn (mục 7.5) | – |
| 103 | Ô bảng (Hình 8 / cột 4) | Có | Đã chèn (mục 7.5) | – |
| 103 | Ô bảng (Hình 9 / cột 4) | Có (cần đổi sang PDF, cùng style) | Đã chèn (mục 7.6) | – |
| 103 | Ô bảng (Hình 10 / cột 4) | Có | Đã chèn (mục 7.6) | – |
| 103 | Ô bảng (Hình 12 / cột 4) | Chờ Hùng chuẩn hóa style | Đã chèn (mục 7.4.1) | – |
| 103 | Ô bảng (Hình 12 / cột 3) | figures/e6_free_rider | figures/e6_free_rider.pdf | – |
| 103 | Ô bảng (Bảng 8 / cột 2) | ε – AUPRC trên hai dataset; số cặp có lợi so với local | ε – AUPRC trên hai dataset, kèm MLP và XGBoost cục bộ | – |
| 105 | Câu/cụm từ | Ghi chú cho 28/12: cần chuẩn hóa style hình (Hùng làm theo lịch ngày 10/12) trước khi đưa vào bài. | Ghi chú: các hình đã chèn là bản PNG tạo lại ngày 28/12. Trước khi nộp nên thay bằng bản PDF và thống nhất ngôn ngữ, kiểu chữ giữa các hình (chữ trong Hình 11a–d đang là tiếng Anh). | – |

### 7.3 E5: giá trị liên minh và các quy tắc chia thưởng

Tương quan đổi theo mốc và phần lớn do cách tính.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 118 | Câu/cụm từ | Đóng góp và lợi ích nhận được ngược chiều. | Tương quan giữa đóng góp và lợi ích chưa nói lên động lực. | results/e5_gain_correlation.csv |
| 118 | Câu/cụm từ | Tương quan hạng giữa Shapley và gain_global của E2 là −0,42 ở α = 1: ngân hàng đóng góp nhiều thường được lợi ít. Với 5 hạt giống chỉ nên mô tả. | Tương quan hạng giữa Shapley và gain_global của E2 là −0,74, −0,86 và −0,40 ở α = 100, 1 và 0,1, nhưng phần lớn do cách tính: trong một hạt giống mọi ngân hàng nhận cùng một mô hình FL, nên gain_global chỉ khác nhau ở AUPRC của MLP cục bộ, còn Shapley chủ yếu […] | results/e5_gain_correlation.csv |
| 118 | Hình thêm mới | – | Hình 5. Trái: giá trị liên minh v(S) theo số ngân hàng, trung bình ± độ lệch chuẩn qua mọi liên minh và hạt giống. Phải: tỉ trọng Shapley so với tỉ trọng dữ liệu train của từng ngân hàng (thang log); đường ngang là chia đều, đường đứt là chia theo kích thước. | results/e5_coalitions.csv, results/e5_shapley.csv |
| 115 | Câu/cụm từ | chiếm 88–90 % tổng Shapley | chiếm 87,5–90,4 % tổng Shapley | results/e5_decomposition.csv |
| 120 | Câu/cụm từ | tức khoảng 60 %, 20 % và 6 % | tức khoảng 61 %, 20 % và 6 % | results/e5_appendix_montecarlo.csv |

### 7.1 Thiết lập chung

Định nghĩa mốc và nói rõ nó được chọn sau khi thấy lỗi.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 100 | Ô bảng (E6 / cột 3) | U = gain_global(ε) − c(ε; k), không train | U = gain_global(ε) − c(ε; k). Quyết định tĩnh không train thêm; vòng lặp tham gia train lại các liên minh nhỏ hơn | docs/E6_LOOP_REPORT.md |

### 7.4 E6: động lực tham gia theo ε và chi phí riêng tư

Số cặp tham gia tính lại; bỏ đoạn về hiện vật của mốc cũ.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 122 | Câu/cụm từ | trừ AUPRC của MLP local (từ E3 v2) | trừ AUPRC của MLP cục bộ 100 epoch (từ E3 v2) | – |
| 131 | Ô bảng (1 / cột 3) | 23 | 20 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 4) | 23 | 20 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 5) | 23 | 20 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 3) | 14 | 12 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 4) | 14 | 12 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 5) | 14 | 12 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 3) | 8 | 6 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 4) | 6 | 5 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 5) | 6 | 5 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 3) | 7 | 3 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 5) | 1 | 0 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 3) | 3 | 2 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 4) | 1 | 0 | results/e6_best_choice.csv |
| 131 | Ô bảng (1 / cột 5) | 1 | 0 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 3) | 16 | 11 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 4) | 16 | 11 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 5) | 16 | 11 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 3) | 13 | 4 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 4) | 13 | 4 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 5) | 13 | 4 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 3) | 10 | 4 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 4) | 9 | 3 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 5) | 7 | 2 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 3) | 9 | 3 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 4) | 4 | 1 | results/e6_best_choice.csv |
| 131 | Ô bảng (0,1 / cột 5) | 4 | 0 | results/e6_best_choice.csv |
| 133 | Câu/cụm từ | số cặp muốn tham gia bằng đúng số cặp gain_global > 0 của E3: không DP là 23/25 (α = 1) và 20/25 (α = 0,1); ε = 8 chỉ còn 14/25 và 15/25; ε ≤ 1 chỉ còn 1/25. | số cặp muốn tham gia bằng đúng số cặp gain_global > 0 của E3: không DP là 20/25 (α = 1) và 20/25 (α = 0,1); ε = 8 chỉ còn 12/25 và 7/25; ε ≤ 1 nhiều nhất 1/25. Nếu tính trên test riêng của ngân hàng (gain_own, rất nhiễu, chỉ để mô tả) thì không DP chỉ còn […] | results/e6_k0_by_eps.csv, results/e6_k0_by_eps_own.csv |
| 135 | Câu/cụm từ | Ngân hàng chỉ tự chọn DP khi chi phí tuyến tính và k ≥ 0,1. | DP chỉ được chọn khi k ≥ 0,1, và chủ yếu dưới chi phí tuyến tính. | results/e6_choice_pairs.csv |
| 135 | Câu/cụm từ | Với dạng log hoặc bão hòa, ε = 8 đã chịu 78–98 % chi phí tối đa nên DP hầu như không bao giờ được chọn. | Trong các cặp còn tham gia ở k ≥ 0,1, 18/22 lựa chọn dưới dạng tuyến tính là một ε hữu hạn, so với 7/26 dưới dạng log và bão hòa (đều là ε = 2). Với hai dạng sau, ε = 8 đã chịu 78–98 % chi phí tối đa nên DP ít khi được chọn. | results/e6_choice_pairs.csv |
| 136 | Câu/cụm từ | chỉ còn 1–10 trong 25 cặp tham gia. Ở α = 1 với dạng log hoặc bão hòa, cặp duy nhất còn lại là ngân hàng có MLP local sụp (AUPRC 0,0009): đây là hiện vật chứ […] | chỉ còn 0–4 trong 25 cặp tham gia. Các cặp còn lại ở k = 0,2 là ngân hàng có MLP cục bộ thấp (0,50–0,66 AUPRC). | results/e6_best_choice.csv, results/e6_choice_pairs.csv |
| 137 | Câu/cụm từ | Ngân hàng ít ca gian lận được lợi nhiều nhất (tương quan hạng giữa gain_global và số ca gian lận khoảng −0,5). | Ngân hàng ít ca gian lận có xu hướng được lợi nhiều hơn (tương quan hạng giữa gain_global và số ca gian lận, trung bình qua hạt giống, là −0,60 ở α = 1 và −0,35 ở α = 0,1). | results/e3_v2_bank_gain.csv |
| 137 | Câu/cụm từ | MLP local của ngân hàng | MLP cục bộ của ngân hàng | – |
| 137 | Đoạn thêm mới | – | Độ nhạy theo mốc cục bộ. Khi không DP và không tính chi phí riêng tư, số cặp được lợi là 10–23 trên 25 tùy mốc. Với XGBoost cục bộ chỉ còn 10/25 (α = 1) và 15/25 (α = 0,1), và ở ε = 8 còn 5/25 và 7/25. Điểm không đổi qua cả sáu mốc: ở k ≤ 0,05 không cặp nào […] | results/e6_baseline_sensitivity.csv, results/e6_choice_pairs_*.csv |
| 137 | Hình thêm mới | – | Hình 6. Tỉ lệ cặp (ngân hàng, hạt giống) có lợi ích ròng U > 0 ở từng mức ε cố định, theo k, dạng chi phí và α. Mốc: MLP cục bộ 100 epoch. | results/e6_participation.csv |
| 137 | Đoạn thêm mới | – | Khi ngân hàng được phép rời đi. Các số trên hỏi mỗi ngân hàng một lần, với giả định cả năm cùng ở lại. Chúng tôi mô phỏng thêm một vòng lặp: ngân hàng có U ≤ 0 rời đi, liên minh còn lại train lại từ đầu, rồi hỏi tiếp cho đến khi không ai rời; còn ít hơn hai […] | results/e6_loop_summary.csv |
| 137 | Bảng thêm mới | – | Vòng lặp tham gia: hỏi một lần → sau vòng lặp, trên 25, chi phí tuyến tính (9 dòng) | results/e6_loop_summary.csv |
| 137 | Đoạn thêm mới | – | Vòng lặp khi có DP. Ở α = 0,1, liên minh tan rã ở cả 5 hạt giống với mọi ε hữu hạn, kể cả khi k = 0. Khi đó chi phí riêng tư bằng 0, nên nguyên nhân là DP làm giảm AUPRC chứ không phải dạng c(ε) được giả định. Ở α = 1 thì vẫn phụ thuộc vào chi phí: với k = 0 […] | results/e6_loop_summary.csv |
| 137 | Hình thêm mới | – | Hình 13. Số ngân hàng còn lại (trên 25) khi hỏi một lần và sau vòng lặp tham gia. Mốc: MLP cục bộ 100 epoch. | results/e6_loop_summary.csv |

### 7.4.1 Tình huống free-rider

Bỏ phát hiện “free-rider là ngân hàng nhỏ, tự train yếu”: 3/5 cặp cũ là ô mà MLP dừng sớm bị sụp.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 140 | Câu/cụm từ | (FedAvg 100 vòng trừ MLP local, trên test toàn cục) | (FedAvg 100 vòng trừ MLP cục bộ 100 epoch, trên test toàn cục) | – |
| 142 | Ô bảng (α / cột 8) | MLP local | MLP cục bộ | – |
| 142 | Ô bảng (0,1 / cột 3) | 5 | 6 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 4) | +0,540 | +0,124 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 5) | +0,011 | −0,022 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 6) | 14 | 15 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 7) | 2 641 | 44 246,5 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 8) | 0,201 | 0,620 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 3) | 17 | 14 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 4) | +0,126 | +0,045 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 5) | +0,041 | +0,047 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 6) | 15 | 15,5 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 7) | 20 941 | 7 076,5 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 8) | 0,615 | 0,695 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 3) | 3 | 5 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 4) | −0,003 | +0,003 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 5) | +0,073 | +0,092 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 6) | 177 | 15 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (0,1 / cột 7) | 39 685 | 43 899 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 3) | 4 | 5 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 4) | +0,139 | +0,130 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 5) | +0,001 | +0,003 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 6) | 28,5 | 31 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 7) | 21 480 | 24 047 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 8) | 0,643 | 0,658 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 3) | 17 | 15 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 4) | +0,118 | +0,059 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 5) | +0,007 | +0,006 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 6) | 45 | 41 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 8) | 0,665 | 0,722 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 3) | 4 | 5 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 4) | +0,039 | +0,024 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 5) | +0,038 | +0,034 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 6) | 52 | 49 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 7) | 44 528 | 36 221 | results/e6_free_rider_groups.csv |
| 142 | Ô bảng (1 / cột 8) | 0,743 | 0,758 | results/e6_free_rider_groups.csv |
| 145 | Ô bảng (0,1 / cột 3) | 5/5 · 5/5 · 5/5 | 6/6 · 6/6 · 6/6 | results/e6_free_rider.csv |
| 145 | Ô bảng (0,1 / cột 4) | 11/17 · 11/17 · 11/17 | 5/14 · 5/14 · 5/14 | results/e6_free_rider.csv |
| 145 | Ô bảng (0,1 / cột 5) | 0/3 · 0/3 · 0/3 | 0/5 · 0/5 · 0/5 | results/e6_free_rider.csv |
| 145 | Ô bảng (0,1 / cột 3) | 5/5 · 5/5 · 5/5 | 2/6 · 2/6 · 2/6 | results/e6_free_rider.csv |
| 145 | Ô bảng (0,1 / cột 4) | 8/17 · 8/17 · 8/17 | 2/14 · 2/14 · 2/14 | results/e6_free_rider.csv |
| 145 | Ô bảng (0,1 / cột 5) | 0/3 · 0/3 · 0/3 | 0/5 · 0/5 · 0/5 | results/e6_free_rider.csv |
| 145 | Ô bảng (0,1 / cột 3) | 5/5 · 5/5 · 4/5 | 2/6 · 2/6 · 1/6 | results/e6_free_rider.csv |
| 145 | Ô bảng (0,1 / cột 4) | 5/17 · 4/17 · 3/17 | 2/14 · 1/14 · 1/14 | results/e6_free_rider.csv |
| 145 | Ô bảng (0,1 / cột 5) | 0/3 · 0/3 · 0/3 | 0/5 · 0/5 · 0/5 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 3) | 4/4 · 4/4 · 4/4 | 5/5 · 5/5 · 5/5 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 4) | 9/17 · 9/17 · 9/17 | 6/15 · 6/15 · 6/15 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 5) | 1/4 · 1/4 · 1/4 | 1/5 · 1/5 · 1/5 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 3) | 3/4 · 2/4 · 2/4 | 3/5 · 3/5 · 3/5 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 4) | 5/17 · 4/17 · 4/17 | 3/15 · 2/15 · 2/15 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 5) | 0/4 · 0/4 · 0/4 | 0/5 · 0/5 · 0/5 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 3) | 3/4 · 1/4 · 0/4 | 1/5 · 1/5 · 0/5 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 4) | 4/17 · 1/17 · 1/17 | 2/15 · 1/15 · 0/15 | results/e6_free_rider.csv |
| 145 | Ô bảng (1 / cột 5) | 0/4 · 0/4 · 0/4 | 0/5 · 0/5 · 0/5 | results/e6_free_rider.csv |
| 147 | Câu/cụm từ | Ở α = 0,1, free-rider là ngân hàng nhỏ và tự train yếu. | Nhóm được lợi nhiều, đóng góp ít không nhất thiết là ngân hàng nhỏ. | results/e6_free_rider_groups.csv, results/e6_free_rider_old_new.csv |
| 147 | Câu/cụm từ | Mỗi hạt giống có đúng một cặp như vậy (5 cặp): trung vị 2 641 mẫu train và 14 ca gian lận, MLP local 0,201 AUPRC, lợi ích +0,540 nhưng đóng góp leave-one-out […] | Nhóm này có 6 cặp ở α = 0,1 và 5 cặp ở α = 1: lợi ích +0,124 và +0,130, đóng góp leave-one-out −0,022 và +0,003, MLP cục bộ 0,620 và 0,658. Trung vị số mẫu train là 44 246,5 ở α = 0,1 (nhóm other: 7 076,5) và 24 047 ở α = 1 (other: 30 387), nên không thấy […] | results/e6_free_rider_groups.csv, results/e6_free_rider_old_new.csv |
| 148 | Câu/cụm từ | Nhóm đóng góp nhiều nhưng được lợi ít là ngân hàng lớn, tự train đã tốt. | Nhóm đóng góp nhiều nhưng được lợi ít là ngân hàng tự train đã tốt. | results/e6_free_rider_groups.csv, results/e6_free_rider.csv |
| 148 | Câu/cụm từ | MLP local 0,738 (α = 0,1, 3 cặp) và 0,743 (α = 1, 4 cặp), lợi ích −0,003 và +0,039, đóng góp +0,073 và +0,038. Gần như không cặp nào còn tham gia: 0/3 và 0/4 ở […] | MLP cục bộ 0,738 (α = 0,1, 5 cặp) và 0,758 (α = 1, 5 cặp), lợi ích +0,003 và +0,024, đóng góp +0,092 và +0,034. Không cặp nào còn tham gia ở k = 0,1, ở cả ba dạng chi phí. Tuy vậy, lợi ích thấp (và do đó MLP cục bộ cao) đã nằm sẵn trong định nghĩa nhóm, nên […] | results/e6_free_rider_groups.csv, results/e6_free_rider.csv |
| 149 | Câu/cụm từ | Lợi ích và đóng góp gần như không liên quan. | Quan hệ giữa lợi ích và đóng góp chưa kết luận được. | results/e5_gain_correlation.csv, results/e6_baseline_sensitivity.csv |
| 149 | Câu/cụm từ | Tương quan hạng giữa hai đại lượng, trung bình qua hạt giống, là +0,10 (α = 0,1) và +0,06 (α = 1). Với Shapley, tương quan là +0,20 (α = 0,1) và −0,42 (α = 1), […] | Tương quan hạng giữa lợi ích và đóng góp leave-one-out, trung bình qua hạt giống, là −0,42 (α = 0,1) và −0,16 (α = 1), nhưng dấu đổi theo mốc cục bộ: từ −0,66 đến +0,20 qua sáu mốc. Với Shapley, tương quan là −0,40 (α = 0,1) và −0,86 (α = 1), phần lớn do cách […] | results/e5_gain_correlation.csv, results/e6_baseline_sensitivity.csv |
| 150 | Câu/cụm từ | Khác biệt giữa các nhóm rõ ở α = 0,1, mờ hơn ở α = 1. | Các nhóm khác nhau chủ yếu ở MLP cục bộ. | results/e6_free_rider_groups.csv |
| 150 | Câu/cụm từ | Ở α = 1 ba nhóm có kích thước và MLP local gần nhau (0,643 / 0,665 / 0,743). | MLP cục bộ tăng dần từ free_rider qua other đến under_rewarded: 0,620 / 0,695 / 0,738 ở α = 0,1 và 0,658 / 0,722 / 0,758 ở α = 1. Thứ tự này là hệ quả của cách chia nhóm theo lợi ích. Ở α = 0,1, trung vị số ca gian lận của ba nhóm gần như bằng nhau (15 / 15,5 […] | results/e6_free_rider_groups.csv |
| 151 | Câu/cụm từ | Mỗi nhóm chỉ có 3–5 cặp (ngân hàng, hạt giống) | Nhóm free_rider và under_rewarded chỉ có 5–6 cặp (ngân hàng, hạt giống) | results/e6_free_rider_groups.csv |
| 152 | Câu/cụm từ | Còn chờ Hùng: hình e6_free_rider (đang chuẩn hóa style) chưa đưa vào bài. Số liệu mục 7.4.1 lấy từ E6_FREE_RIDER_REPORT. | Số liệu mục 7.4.1 lấy từ results/e6_free_rider_groups.csv và results/e6_free_rider.csv (diễn giải trong E6_FREE_RIDER_REPORT); Hình 12 vẽ từ cùng số liệu. | – |
| 152 | Hình thêm mới | – | Hình 12. Tỉ lệ cặp còn tham gia theo k của từng nhóm khi chọn ε tốt nhất. Đóng góp: leave-one-out; mốc: MLP cục bộ 100 epoch. | results/e6_free_rider.csv |

### 7.5 E4: tấn công suy đoán thành viên lên mô hình E3 v2

Giữ số E4; thêm mục 7.5.1 (canary, LiRA) vì tấn công mạnh hơn phát hiện được rò rỉ khi không DP.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 155 | Ô bảng (1 / cột 5) | 0,498 ± 0,003 | 0,498 ± 0,002 | results/e4_mia_summary.csv |
| 155 | Ô bảng (0,1 / cột 5) | 0,500 ± 0,002 | 0,500 ± 0,001 | results/e4_mia_summary.csv |
| 159 | Câu/cụm từ | DP kéo AUC trên mẫu gian lận về gần 0,5. | Khi có DP, AUC trung bình trên mẫu gian lận gần 0,5 hơn. | – |
| 159 | Câu/cụm từ | vì ngay cả khi không DP khoảng tin cậy cũng chứa 0,5. | vì ngay cả khi không DP khoảng tin cậy cũng chứa 0,5. Chỉ với các tấn công này thì chưa phân biệt được “DP chặn rò rỉ” với “tấn công quá yếu để thấy rò rỉ”; mục 7.5.1 bổ sung đối chứng dương và tấn công mạnh hơn. | LIMITATIONS.md |
| 163 | Hình thêm mới | – | Hình 7a. AUC của tấn công ngưỡng loss theo mức riêng tư, gộp 5 ngân hàng, trung bình ± độ lệch chuẩn qua 5 hạt giống. Trái: mẫu gian lận; phải: mẫu hợp lệ. | results/e4_mia_summary.csv |
| 163 | Hình thêm mới | – | Hình 7b. AUPRC trên test toàn cục so với AUC tấn công; mỗi điểm là một mức riêng tư. | results/e4_tradeoff.csv |
| 163 | Hình thêm mới | – | Hình 8. ROC của tấn công ngưỡng loss trên mẫu gian lận, mỗi đường một hạt giống, kèm đường cận DP TPR = e^ε · FPR + δ. Chỉ vẽ phần FPR ≥ 1/n. Vài đường chạm hoặc nhỉnh hơn cận ở ε nhỏ là nhiễu lấy mẫu, không phải vi phạm có ý nghĩa thống kê. | results/e4_mia_roc.csv |
| 157 | Câu/cụm từ | không rò rỉ đo được, kể cả không DP | tấn công loss không đo được rò rỉ, kể cả không DP | – |
| 157 | Câu/cụm từ | nên không học thuộc từng mẫu. | nên hầu như không học thuộc từng mẫu; LiRA vẫn phát hiện được rò rỉ nhỏ ở nhóm này (mục 7.5.1). | results/ext2_lira_summary.csv |
| 163 | Câu/cụm từ | không viết “mô hình không rò rỉ”. | không viết “mô hình không rò rỉ”. Phải nêu kèm kết quả của mục 7.5.1, vì LiRA phát hiện được rò rỉ trên mô hình không DP. | results/ext2_lira_summary.csv |
| 163 | Tiêu đề thêm mới | – | 7.5.1 Tấn công mạnh hơn và đối chứng dương | – |
| 163 | Đoạn thêm mới | – | Mục này trả lời hai câu hỏi E4 để ngỏ: tấn công có phát hiện được rò rỉ khi rò rỉ chắc chắn tồn tại không, và một kẻ tấn công mạnh hơn có thấy gì không. Quy tắc được ghi trước khi chạy. Chúng tôi xét ba mức kẻ tấn công: người ngoài chỉ thấy mô hình cuối; một […] | docs/EXT_PROTOCOL.md, docs/EXT_PROTOCOL_3.md |
| 163 | Đoạn thêm mới | – | Đối chứng dương bằng canary. Ở mỗi ngân hàng, 200 giao dịch hợp lệ bị lật nhãn thành gian lận; một nửa đưa vào train, một nửa để ngoài. Khi không DP, cả ba mức tấn công đều phát hiện được rò rỉ. DP với ε = 8 và ε = 2 làm giảm AUC có ý nghĩa với người ngoài và […] | results/ext_canary_attacks_summary.csv |
| 163 | Bảng thêm mới | – | AUC tấn công canary (5 hạt giống, CI t 95 %) (3 dòng) | results/ext_canary_attacks_summary.csv |
| 163 | Đoạn thêm mới | – | LiRA trên giao dịch thật. LiRA [23] so điểm của một mẫu với điểm của chính mẫu đó trên các shadow model có và không có nó. Với mỗi trong 5 cách chia dữ liệu, chúng tôi train 32 mô hình không DP, mỗi mô hình trên một nửa dữ liệu, rồi lần lượt lấy từng mô hình […] | results/ext2_lira_summary.csv |
| 163 | Bảng thêm mới | – | AUC của LiRA trên giao dịch thật, 5 cách chia (4 dòng) | results/ext3_dp_lira_summary.csv |
| 163 | Đoạn thêm mới | – | Như vậy, kết luận “không phát hiện được rò rỉ” ở trên là do tấn công loss yếu và cỡ mẫu nhỏ, không phải vì mô hình không rò rỉ. Giới hạn: mô hình mục tiêu chỉ train trên một nửa dữ liệu, và kẻ tấn công biết phân phối dữ liệu lẫn cấu hình train. Mô hình không […] | results/ext2_lira_summary.csv |

### 7.6 Bộ dữ liệu thứ hai: Sparkov (kiểm tra tính khái quát của E1 và E3)

Thêm E2, E4, E6 trên Sparkov, mục 7.7 (XGBoost liên kết) và 7.8 (chi phí). Hai bộ nay dùng chung quy tắc MLP cục bộ; sửa câu nói mọi khác biệt được quyết định trước khi xem kết quả.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 166 | Câu/cụm từ | Có hai khác biệt, đều quyết định trước khi xem kết quả mô hình. | Có hai khác biệt. Khác biệt (1) được chọn chỉ dựa trên kích thước phân vùng, trước khi xem kết quả mô hình; khác biệt (2) được đổi sau khi chẩn đoán quá trình train cho thấy MLP chưa hội tụ, không dựa vào kết quả test. | docs/DATASET2_REPORT.md |
| 166 | Câu/cụm từ | Trần 100 epoch cho MLP tập trung và MLP local | Trần 100 epoch cho MLP tập trung dừng sớm | – |
| 166 | Câu/cụm từ | vì trần 30 bị chạm ở 15/15 lần chạy MLP tập trung và 24/25 lần MLP local (α = 100), tức baseline chưa hội tụ; ở ULB trần 30 gần như không bị chạm. | vì trần 30 bị chạm ở 15/15 lần chạy, tức baseline chưa hội tụ; ở ULB là 0/15 lần. | results/mlp_epochs_summary.csv |
| 167 | Câu/cụm từ | Mốc “tự train” không thống nhất giữa hai bộ. | Mốc “tự train” dùng chung cho hai bộ. | configs/e1_local_ep100.yaml, configs/e1_sparkov_local_ep100.yaml |
| 167 | Câu/cụm từ | Do khác biệt (2), hai bộ dữ liệu không dùng cùng ngân sách huấn luyện cho MLP baseline; chúng tôi giữ nguyên và nêu rõ thay vì chạy lại. Căn cứ là chẩn đoán […] | Cả hai bộ dữ liệu dùng MLP cục bộ 100 epoch cố định, lấy epoch cuối, không dùng validation (mục 7.1), nên các hiệu FL trừ MLP cục bộ tính theo cùng một quy tắc. Khác biệt (2) chỉ còn áp cho MLP tập trung. Các bản MLP cục bộ dừng sớm chuyển vào phụ lục. | configs/e1_local_ep100.yaml, configs/e1_sparkov_local_ep100.yaml |
| 169 | Ô bảng (MLP cục bộ (100 epoch) / cột 1) | MLP local | MLP cục bộ (100 epoch) | – |
| 169 | Ô bảng (XGBoost cục bộ / cột 1) | XGBoost local | XGBoost cục bộ | – |
| 169 | Ô bảng (MLP cục bộ (100 epoch) / cột 2) | 0,505 ± 0,043 | 0,556 ± 0,031 | results/e1_sparkov_*runs.csv |
| 169 | Ô bảng (MLP cục bộ (100 epoch) / cột 5) | 0,701 ± 0,022 | 0,744 ± 0,006 | results/e1_*runs.csv |
| 169 | Ô bảng (XGBoost cục bộ / cột 5) | – | 0,779 ± 0,019 | results/e1_*runs.csv |
| 169 | Ô bảng (MLP cục bộ (100 epoch) / cột 3) | 0,406 ± 0,050 | 0,453 ± 0,054 | results/e1_sparkov_*runs.csv |
| 169 | Ô bảng (MLP cục bộ (100 epoch) / cột 6) | 0,674 ± 0,066 | 0,716 ± 0,020 | results/e1_*runs.csv |
| 169 | Ô bảng (XGBoost cục bộ / cột 6) | – | 0,754 ± 0,035 | results/e1_*runs.csv |
| 169 | Ô bảng (MLP cục bộ (100 epoch) / cột 4) | 0,225 ± 0,080 | 0,282 ± 0,084 | results/e1_sparkov_*runs.csv |
| 169 | Ô bảng (MLP cục bộ (100 epoch) / cột 7) | 0,547 ± 0,088 | 0,685 ± 0,029 | results/e1_*runs.csv |
| 169 | Ô bảng (XGBoost cục bộ / cột 7) | – | 0,667 ± 0,086 | results/e1_*runs.csv |
| 170 | Câu/cụm từ | Bảng 7. AUPRC của E1 (min20). MLP local và MLP tập trung của Sparkov dùng trần 100 epoch, của ULB trần 30. Ô trống: report không có số cho ULB; tập trung ULB […] | Bảng 7. AUPRC của E1 (min20). MLP cục bộ ở cả hai bộ là bản 100 epoch cố định; MLP tập trung dừng sớm, trần 100 epoch ở Sparkov và 30 ở ULB. Ô trống: mô hình tập trung không phụ thuộc α, nên với ULB chỉ ghi số gộp ba α là 0,795 ± 0,028 (MLP) và 0,847 ± 0,006 […] | results/e1_central_pooled.csv |
| 171 | Câu/cụm từ | Hiệu FedAvg − MLP local (trung bình 5 ngân hàng, cặp theo hạt giống, CI t 95 %, 4 bậc tự do) là +0,280 [+0,236; +0,325] ở α = 100 (25/25 cặp ngân hàng–hạt […] | Hiệu FedAvg − MLP cục bộ 100 epoch (trung bình 5 ngân hàng, cặp theo hạt giống, CI t 95 %, 4 bậc tự do) là +0,230 [+0,197; +0,263] ở α = 100 (25/25 cặp ngân hàng–hạt giống có lợi), +0,201 [+0,096; +0,307] ở α = 1 (23/25) và +0,043 [−0,159; +0,245] ở α = 0,1 […] | results/fl_vs_local.csv |
| 171 | Câu/cụm từ | Như vậy lợi ích của FL lặp lại ở α = 100 và 1 | Như vậy lợi ích của FL so với MLP cục bộ lặp lại ở α = 100 và 1 | – |
| 171 | Câu/cụm từ | (AUPRC từ 0,078 đến 0,642) | (AUPRC từ 0,078 đến 0,641) | results/e3_sparkov_runs.csv |
| 171 | Câu/cụm từ | Trên ULB, lợi ích ở α = 0,1 có ý nghĩa (+0,194). Với FedAvg 100 vòng (phụ lục) hiệu nhỏ hơn: +0,139, +0,150 và +0,050. | Trên ULB, lợi ích ở α = 0,1 cũng chưa có ý nghĩa với cùng 5 hạt giống (+0,056 [−0,011; +0,122]), nhưng có ý nghĩa với 10 hạt giống (mục 6.2). Với FedAvg 100 vòng (phụ lục) hiệu nhỏ hơn: +0,088, +0,103 và −0,007. So với XGBoost cục bộ, FedAvg 300 vòng chưa […] | results/fl_vs_local.csv |
| 173 | Ô bảng (off 300 vòng / cột 2) | 0,766 ± 0,013 | 0,766 ± 0,012 | results/dataset2_eps_auprc.csv |
| 173 | Ô bảng (off 300 vòng / cột 4) | 0,742 ± 0,036 | 0,741 ± 0,036 | results/dataset2_eps_auprc.csv |
| 173 | Ô bảng (clip_only / cột 2) | 0,757 ± 0,022 | 0,756 ± 0,022 | results/dataset2_eps_auprc.csv |
| 173 | Ô bảng (MLP cục bộ 100 epoch (mốc) / cột 1) | MLP local (mốc) | MLP cục bộ 100 epoch (mốc) | – |
| 173 | Ô bảng (MLP cục bộ 100 epoch (mốc) / cột 2) | 0,674 | 0,716 | results/e1_*local_ep100_runs.csv |
| 173 | Ô bảng (MLP cục bộ 100 epoch (mốc) / cột 3) | 0,406 | 0,453 | results/e1_*local_ep100_runs.csv |
| 173 | Ô bảng (MLP cục bộ 100 epoch (mốc) / cột 4) | 0,547 | 0,685 | results/e1_*local_ep100_runs.csv |
| 173 | Ô bảng (MLP cục bộ 100 epoch (mốc) / cột 5) | 0,225 | 0,282 | results/e1_*local_ep100_runs.csv |
| 173 | Dòng bảng thêm mới | – | XGBoost cục bộ / 0,754 / 0,712 / 0,667 / 0,559 | results/e1_runs.csv, results/e1_sparkov_runs.csv |
| 175 | Câu/cụm từ | chỉ 3–6/25 cặp (α = 1) và 5–12/25 cặp (α = 0,1) có lợi so với MLP local; hiệu trung bình âm | chỉ 0–5/25 cặp (α = 1) và 0–5/25 cặp (α = 0,1) có lợi so với MLP cục bộ 100 epoch; hiệu trung bình âm | results/e3_sparkov_vs_local.csv |
| 180 | Câu/cụm từ | các hiệu +0,280, +0,248, +0,100 của Sparkov | các hiệu +0,230, +0,201, +0,043 của Sparkov | results/fl_vs_local.csv |
| 180 | Câu/cụm từ | AUPRC 0,766 ở α = 1 và 0,742 ở α = 0,1, hơn MLP local +0,092 và +0,194. | AUPRC 0,766 ở α = 1 và 0,741 ở α = 0,1, chênh với MLP cục bộ 100 epoch +0,049 [+0,029; +0,069] và +0,056 [−0,011; +0,123]. | results/e3_v2_summary.csv, results/e3_v2_vs_local.csv |
| 180 | Câu/cụm từ | với FedAvg 100 vòng và MLP trần 30; | với FedAvg 100 vòng và các bản MLP cục bộ dừng sớm; | – |
| 180 | Hình thêm mới | – | Hình 9. AUPRC theo ε trên ULB và Sparkov, min20, trung bình ± độ lệch chuẩn qua 5 hạt giống. Đường đứt: MLP cục bộ 100 epoch của từng bộ. Cấu hình DP chọn trên ULB và dùng nguyên cho Sparkov. | results/dataset2_eps_auprc.csv |
| 180 | Hình thêm mới | – | Hình 10. AUPRC theo vòng của FedAvg không DP và clip-only (C = 3), α = 1, min20. Đường mảnh: từng hạt giống; đường đậm: trung bình. | results/e3_v2_history.csv, results/e3_sparkov_history.csv |
| 180 | Đoạn thêm mới | – | E2, E4 và E6 trên Sparkov. Ba thí nghiệm này được bổ sung sau, theo quy tắc ghi trước. FedProx (300 vòng, μ = 0,01 chọn trên hạt giống 97–99) không có lợi ích có ý nghĩa thống kê so với XGBoost cục bộ (+0,014, +0,017 và −0,143 ở α = 100, 1 và 0,1) hay so với […] | results/ext2_sparkov_compare.csv, results/e4_sparkov_mia_summary.csv, results/e6_best_choice*_sparkov.csv |
| 180 | Tiêu đề thêm mới | – | 7.7 XGBoost liên kết | – |
| 180 | Đoạn thêm mới | – | FedAvg chỉ áp dụng được cho mô hình có trọng số lấy trung bình được, trong khi XGBoost là mô hình mạnh nhất ở các mốc cục bộ và gộp dữ liệu. Để tách tác dụng của việc hợp tác khỏi tác dụng của kiến trúc, chúng tôi thêm một bản XGBoost liên kết: mỗi vòng, mỗi […] | src/fed_xgb.py, docs/EXT_PROTOCOL_2.md |
| 180 | Bảng thêm mới | – | XGBoost liên kết, ULB 10 hạt giống, Sparkov 5 hạt giống (6 dòng) | results/ext2_fedxgb_compare.csv |
| 180 | Đoạn thêm mới | – | XGBoost liên kết hơn XGBoost cục bộ ở 5/6 ô (ngoại lệ là Sparkov, α = 0,1) và hơn FedAvg ở cả sáu ô, từ +0,038 đến +0,355 AUPRC. So với XGBoost gộp dữ liệu, nó không phân biệt được ở ULB α = 100 và thấp hơn ở các ô còn lại. Kết quả này cho thấy hợp tác có ích […] | results/ext2_fedxgb_compare.csv |
| 180 | Tiêu đề thêm mới | – | 7.8 Chi phí nghiệp vụ | – |
| 180 | Đoạn thêm mới | – | AUPRC không cho biết ngân hàng tiết kiệm được bao nhiêu tiền. Theo ma trận chi phí của Bahnsen và cộng sự [27], chi phí là tổng tiền gian lận bị bỏ sót cộng 2,50 cho mỗi cảnh báo; độ nhạy dùng 1, 5 và 10, trong đó 10 theo ví dụ của Höppner và cộng sự [28]. […] | docs/EXT_PROTOCOL_2.md |
| 180 | Đoạn thêm mới | – | So sánh không DP. Trên ULB, không phát hiện được khác biệt chi phí có ý nghĩa thống kê giữa FL và mô hình cục bộ ở mức α nào, dù AUPRC có khác biệt. Trên Sparkov, FedAvg còn tốn hơn XGBoost cục bộ ở α = 100 và 0,1 (tỉ lệ tiết kiệm −0,041 và −0,295, p Holm […] | results/cost_compare.csv |
| 180 | Đoạn thêm mới | – | Chi phí riêng tư hòa vốn. Đây là số tiền FL có DP tiết kiệm thêm so với tự train, tức mức lớn nhất ngân hàng chấp nhận trả cho rủi ro riêng tư. Nó thay cho việc giả định k ở mục 7.4. Không ô ε hữu hạn nào có khoảng tin cậy nằm trên 0. Ví dụ ở ULB, α = 1, ε = […] | results/cost_breakeven.csv |

### 8.2 Riêng tư và động lực tham gia

Viết lại cho khớp mục 6–7.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 186 | Câu/cụm từ | (ε = 8 còn 14–15/25 cặp, ε ≤ 1 còn 1/25 khi không tính chi phí) | (khi không tính chi phí, ε = 8 còn 12/25 cặp ở α = 1 và 7/25 ở α = 0,1, ε ≤ 1 nhiều nhất 1/25) | results/e6_k0_by_eps.csv |
| 186 | Câu/cụm từ | DP chỉ được chọn khi chi phí tăng tuyến tính theo ε và đủ lớn (k ≥ 0,1). | DP chỉ được chọn khi chi phí đủ lớn (k ≥ 0,1), chủ yếu ở dạng tuyến tính. | results/e6_choice_pairs.csv |
| 186 | Câu/cụm từ | Ngân hàng nhỏ chịu nhiễu nặng nhất cũng chính là nhóm được lợi nhiều nhất từ FL (ít ca gian lận), nên họ vừa muốn tham gia vừa chịu thiệt nhất. | Ngân hàng ít mẫu phải dùng nhiễu lớn nhất, còn ngân hàng ít ca gian lận có xu hướng được lợi nhiều hơn từ FL; hai nhóm này không nhất thiết trùng nhau. | results/e6_free_rider_groups.csv |
| 186 | Câu/cụm từ | ngân hàng lớn tự train đã tốt đóng góp nhiều nhưng lợi ích gần 0, và gần như không cặp nào còn tham gia khi k = 0,1 (0/3 ở α = 0,1 và 0/4 ở α = 1). Kết quả này […] | ngân hàng tự train đã tốt đóng góp nhiều nhưng lợi ích gần 0, và không cặp nào còn tham gia khi k = 0,1 (0/5 ở α = 0,1 và 0/5 ở α = 1). Kết quả này chỉ mang tính mô tả: mỗi nhóm có 5–6 cặp, và nhóm được chia theo lợi ích nên xu hướng này phần lớn nằm sẵn […] | results/e6_free_rider.csv, results/e6_baseline_sensitivity.csv |

### 8.3 Chất lượng và công bằng của phần thưởng

Viết lại cho khớp mục 6–7.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 188 | Câu/cụm từ | Đóng góp và lợi ích nhận được còn ngược chiều ở α = 1. | Tương quan âm giữa Shapley và lợi ích nhận được phần lớn do cách tính (mục 7.3), nên không dùng làm lập luận về công bằng. | results/e5_gain_correlation.csv |

### 8.1 Chất lượng và riêng tư

Viết lại cho khớp mục 6–7.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 184 | Câu/cụm từ | Phía lợi ích thì E4 cho thấy tấn công dựa trên loss gần như không khai thác được gì từ mô hình cuối, kể cả khi không có DP (AUC 0,498–0,501 trên mẫu hợp lệ), […] | Phía lợi ích, tấn công loss gần như không khai thác được gì từ mô hình cuối, nhưng LiRA phát hiện được rò rỉ khi không có DP (AUC 0,590 trên giao dịch gian lận, 0,519 trên giao dịch hợp lệ). Trên canary, ε = 8 đã đưa AUC từ 0,695 xuống 0,536, với chi phí […] | results/ext2_lira_summary.csv, results/ext_canary_attacks_summary.csv |

### 8.4 Cả ba trục cùng lúc

Viết lại cho khớp mục 6–7.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 190 | Câu/cụm từ | nếu rủi ro suy đoán thành viên thực tế đã thấp ngay cả khi không DP (E4), thì lý do để chấp nhận chi phí của DP nằm ở bảo đảm hình thức và yêu cầu quy định hơn […] | rủi ro suy đoán thành viên đo được khi không DP là có thật nhưng nhỏ (mục 7.5.1), nên lý do để chấp nhận chi phí của DP nằm ở bảo đảm hình thức và yêu cầu quy định nhiều hơn là ở mức rò rỉ đã đo. | results/ext2_lira_summary.csv |

### 8.5 Tính khái quát giữa hai bộ dữ liệu

Viết lại cho khớp mục 6–7.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 192 | Câu/cụm từ | kết luận định tính về lợi ích của FL so với tự train lặp lại ở α = 100 và 1, | lợi thế của FedAvg và FedProx so với XGBoost cục bộ trên ULB không lặp lại. Kết luận định tính về lợi ích của FL so với MLP tự train lặp lại ở α = 100 và 1, lợi thế của XGBoost liên kết so với FedAvg cũng lặp lại, | results/fl_vs_local.csv |

### 8.2 Riêng tư và động lực tham gia

Viết lại cho khớp mục 6–7.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 186 | Câu/cụm từ | nhưng kết luận phụ thuộc vào dạng c(ε) do nhóm giả định. | nhưng kết luận về việc chọn DP phụ thuộc vào dạng c(ε) do nhóm giả định. Khi ngân hàng được phép rời đi (mục 7.4), liên minh tan rã từ k = 0,1 dù không có DP. Với cấu hình DP v2 ở α = 0,1, liên minh tan rã ở mọi ε hữu hạn ngay cả khi k = 0, nên kết luận này […] | results/e6_loop_summary.csv |

### 8.3 Chất lượng và công bằng của phần thưởng

Viết lại cho khớp mục 6–7.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 188 | Câu/cụm từ | Gợi ý để thử (chưa chạy): lấy mốc v(∅) là mô hình tốt nhất tự train được, để Shapley đo đóng góp cho hợp tác. | Đổi mốc v(∅) sang mô hình tự train tốt nhất không khắc phục được điều này: cách đó chỉ trừ cùng một hằng số khỏi Shapley của mọi ngân hàng, nên thứ hạng trong một hạt giống giữ nguyên. Muốn đo riêng đóng góp cho hợp tác cần một trò chơi khác, chẳng hạn w(S) = […] | Suy ra từ công thức Shapley |

### 9. Limitations

Viết lại cả mục: xếp thành 5 nhóm và một mục hướng khắc phục; mỗi ý nêu hạn chế, hệ quả và cách xử lý; bỏ ghi chú nội bộ ở cuối.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 193 | Đoạn thêm mới | – | Các hạn chế dưới đây được nhóm theo loại kết luận mà chúng ảnh hưởng. Với mỗi điểm, chúng tôi nêu hạn chế, hệ quả đối với kết luận và cách bài đã xử lý, nếu có. Có ba điều bài chưa chứng minh được: FedAvg hơn XGBoost cục bộ một cách nhất quán giữa hai bộ dữ […] | LIMITATIONS.md |
| 193 | Tiêu đề thêm mới | – | 9.1 Độ tin cậy thống kê và cách đo | – |
| 193 | Đoạn thêm mới | – | Ít hạt giống. Các so sánh không DP trên ULB dùng 10 hạt giống; mọi phần còn lại chỉ có 5, nên khoảng tin cậy rộng: với FL có DP so với MLP cục bộ, khoảng ±0,02 ở α = 1, ε ≥ 2 nhưng ±0,25–0,40 ở α = 0,1, ε ≥ 1. Ở α = 0,1, bài vì vậy không phân biệt được các […] | results/e3_v2_vs_local.csv |
| 193 | Đoạn thêm mới | – | Test nhỏ và cố định. Test toàn cục của ULB chỉ có 95 ca gian lận và giống nhau ở mọi hạt giống. Độ lệch chuẩn qua hạt giống phản ánh phép chia ngân hàng, khởi tạo và thứ tự batch, không phản ánh sai số do chọn tập test, nên độ bất định thật có thể lớn hơn mức […] | LIMITATIONS.md |
| 193 | Đoạn thêm mới | – | Lợi ích đo trên phân phối chung. Lợi ích chính (gain_global) đo trên test toàn cục, không phải trên dữ liệu riêng của ngân hàng. Trên test riêng, FedAvg hơn MLP cục bộ ở 16, 18 và 13 trên 25 cặp (α = 100, 1, 0,1), so với 25, 21 và 20 trên test toàn cục, và CI […] | results/e2_bank_gain_summary.csv |
| 193 | Đoạn thêm mới | – | Nhãn ngân hàng không ổn định. Mỗi hạt giống chia lại dữ liệu nên bank_id không chỉ cùng một ngân hàng qua các hạt giống. Chúng tôi không lấy trung bình theo bank_id mà nhóm theo đặc điểm như số mẫu và số ca gian lận. | LIMITATIONS.md |
| 193 | Tiêu đề thêm mới | – | 9.2 Mốc so sánh và tinh chỉnh | – |
| 193 | Đoạn thêm mới | – | Mốc tự train được chọn lại sau khi thấy kết quả. Quy tắc MLP cục bộ 100 epoch được chọn sau khi phát hiện lỗi dừng sớm và khi đã có số E5, nên là một bậc tự do của người nghiên cứu. Mốc mới mạnh hơn mốc cũ và làm lợi ích của FL nhỏ đi. Bài báo kèm bản 300 […] | LIMITATIONS.md |
| 193 | Đoạn thêm mới | – | Lợi ích của FL phụ thuộc vào mốc và bộ dữ liệu. Trên ULB với 10 hạt giống, FedAvg hơn XGBoost cục bộ ở α = 100 và 0,1 (p Holm 0,026 và 0,012), không ở α = 1 (p Holm 0,091). Phân tích này gồm cả 5 hạt giống đã biết kết quả; 5 hạt giống mới cùng dấu nhưng tự […] | results/ext_fl_vs_local.csv, results/ext2_sparkov_compare.csv |
| 193 | Đoạn thêm mới | – | MLP không phải họ mô hình mạnh nhất. XGBoost liên kết hơn FedAvg ở mọi ô đã thử (mục 7.7), nên các kết luận về DP, Shapley và động lực dựa trên MLP có thể không chuyển sang mô hình cây. Bài chưa có bản XGBoost liên kết với DP. | results/ext2_fedxgb_compare.csv |
| 193 | Đoạn thêm mới | – | Chi phí nghiệp vụ lấy từ tài liệu. Mức 2,50 cho mỗi cảnh báo không phải số đo của ngân hàng, và kết quả nhạy với cách chọn ngưỡng: validation của một ngân hàng có rất ít ca gian lận, nên ở α = 0,1 ngưỡng chọn được rất bất ổn. | results/cost_compare.csv |
| 193 | Đoạn thêm mới | – | XGBoost cục bộ nhạy với số luồng. Khi chạy lại với 1 luồng thay vì 2 luồng như cấu hình, AUPRC trung bình của XGBoost cục bộ đổi 0,005–0,014 tùy α, và một ngân hàng riêng lẻ đổi tới 0,33. Kết luận so sánh với FedAvg và FedProx không đổi, nhưng không nên diễn […] | Chạy lại ngày 28/12, docs/MANUSCRIPT_CHANGES.md mục 2 |
| 193 | Đoạn thêm mới | – | Tinh chỉnh không đối xứng. Cấu hình FedAvg đã được chọn, còn MLP tập trung và cục bộ chưa tinh chỉnh, nên so sánh có thể nghiêng về phía FL. Số epoch cục bộ của FedAvg được chọn theo giao thức cũ (mục 4) và chưa so lại. Cấu hình DP được tinh chỉnh lần thứ hai […] | LIMITATIONS.md |
| 193 | Tiêu đề thêm mới | – | 9.3 Dữ liệu và tính khái quát | – |
| 193 | Đoạn thêm mới | – | Ngân hàng mô phỏng. ULB là dữ liệu thật đã qua PCA, Sparkov là dữ liệu mô phỏng (999 thẻ). Ngân hàng ở cả hai bộ được tạo bằng phép chia Dirichlet, không phải dữ liệu của các tổ chức thật. Chia Dirichlet chỉ tạo lệch về nhãn và kích thước; khác biệt về khách […] | LIMITATIONS.md |
| 193 | Đoạn thêm mới | – | Bộ dữ liệu thứ hai chỉ kiểm tra được một phần. Trên Sparkov chưa chạy E5 (Shapley, free-rider), LiRA và canary, nên các kết luận đó chỉ dựa trên ULB; cấu hình DP cũng chưa tinh chỉnh riêng. Giao thức cũng khác ở hai điểm: min_legit = 5 000 làm phân vùng ở α = […] | docs/DATASET2_REPORT.md |
| 193 | Đoạn thêm mới | – | Kết quả Sparkov kém ổn định. FedAvg 100 vòng chưa hội tụ trên Sparkov nên so sánh chính dùng bản 300 vòng. Ở α = 0,1, FedAvg dao động mạnh theo hạt giống (0,078–0,641) và hai hạt giống sụp ở mọi ε. Cấu hình DP lấy nguyên từ ULB nên chi phí DP đo được không […] | results/e3_sparkov_runs.csv, docs/DATASET2_REPORT.md |
| 193 | Tiêu đề thêm mới | – | 9.4 Riêng tư và threat model | – |
| 193 | Đoạn thêm mới | – | Phạm vi của bảo đảm DP. Bảo đảm ở mức giao dịch, chưa phải mức khách hàng: người có nhiều giao dịch được bảo vệ yếu hơn giá trị ε công bố. Việc chọn siêu tham số và ngưỡng phân loại dùng dữ liệu riêng tư và nằm ngoài ngân sách ε. Kế toán RDP là cận trên (PRV […] | LIMITATIONS.md |
| 193 | Đoạn thêm mới | – | Chi phí DP phụ thuộc ngân sách huấn luyện. Nhiều ô vẫn đang tăng ở vòng 300, nhất là ε ≤ 2 và α = 0,1, nên số của chúng là mức đo trong ngân sách 300 vòng, chưa phải mức tiệm cận. DP chưa được cài cho FedProx, nên bài chưa biết FedProx có giảm được chi phí […] | docs/E3_REPORT.md |
| 193 | Đoạn thêm mới | – | Phạm vi của các phép tấn công. E4 chỉ dùng tấn công loss trên mô hình cuối. LiRA và canary (mục 7.5.1) mạnh hơn nhưng chỉ chạy ở ULB, α = 1. Với LiRA, mô hình mục tiêu train trên một nửa dữ liệu, và kẻ tấn công biết phân phối và cấu hình train. Tác dụng của […] | results/ext2_lira_summary.csv, results/ext_canary_attacks_summary.csv |
| 193 | Đoạn thêm mới | – | Ít mẫu gian lận để tấn công. Chỉ có khoảng 57 mẫu gian lận mỗi bên (3–45 mỗi ngân hàng), nên riêng E4 không kết luận được về nhóm này. LiRA dùng toàn bộ mẫu train của 32 mô hình nên cho thấy nhóm gian lận bị lộ nhiều hơn, nhưng vẫn không tính được TPR ở FPR […] | docs/E4_REPORT.md |
| 193 | Đoạn thêm mới | – | Đối thủ chưa xét. Bài chưa xét tấn công đầu độc, ngân hàng độc hại hay thông đồng (mục 3.2). | LIMITATIONS.md |
| 193 | Tiêu đề thêm mới | – | 9.5 Đóng góp và động lực tham gia | – |
| 193 | Đoạn thêm mới | – | Shapley chủ yếu đo khả năng tự train. AUPRC không cộng được: tổng v({i}) qua 5 ngân hàng là 3,35–3,64, hơn 4 lần v(N), nên lõi của trò chơi rỗng. Phần thưởng của ba quy tắc chỉ nên đọc là tỉ trọng tương đối, không phải khoản bù. | docs/E5_E6_REPORT.md |
| 193 | Đoạn thêm mới | – | E5 và E6 chưa nối với nhau. Shapley chưa tính với DP, và E6 chưa có chuyển khoản theo Shapley. Hai thí nghiệm cũng khác cấu hình: E5 dùng FedAvg 100 vòng của E1, còn E6 dùng E3 v2 (300 vòng). Mốc tự train khác nhau: v({i}) của E5 là FedAvg một ngân hàng, còn […] | results/e5_gain_correlation.csv |
| 193 | Đoạn thêm mới | – | Mô hình động lực là giả định. Hàm chi phí c(ε; k) và mốc chuẩn hóa ε = 16 là lựa chọn của nhóm, không đo từ dữ liệu, và kết luận về việc ngân hàng chọn DP phụ thuộc trực tiếp vào đó. Kết quả còn phụ thuộc mốc tự train: khi không DP và không tính chi phí, số […] | results/e6_baseline_sensitivity.csv |
| 193 | Đoạn thêm mới | – | Free-rider chỉ theo nghĩa lỏng. Nhóm free-rider và under_rewarded được chia theo lợi ích và đóng góp leave-one-out so với trung vị, nên việc nhóm under_rewarded có lợi ích thấp là hệ quả của định nghĩa, không phải phát hiện độc lập. Mỗi nhóm chỉ có 5–6 cặp […] | results/e6_free_rider_groups.csv |
| 193 | Tiêu đề thêm mới | – | 9.6 Hướng khắc phục | – |
| 193 | Đoạn thêm mới | – | Theo thứ tự ưu tiên, các bước tiếp theo là: (1) đưa DP vào XGBoost liên kết, vì đây là cách học không DP tốt nhất; (2) thêm tổng hợp an toàn (secure aggregation) để máy chủ không thấy từng bản cập nhật, vì ε = 8 chưa cho thấy tác dụng trước máy chủ; (3) chạy […] | – |
| 194 | Đoạn xóa | Số hạt giống ít. 5 hạt giống, khoảng tin cậy rộng (±0,09 ở α = 1, ±0,15–0,25 ở α = 0,1), không đủ phân biệt mức chênh 0,03–0,05. Các cặp (ngân hàng, hạt giống) […] | – | – |
| 195 | Đoạn xóa | Test nhỏ và cố định. Test toàn cục chỉ có 95 ca gian lận và cố định cho mọi hạt giống. | – | – |
| 196 | Đoạn xóa | Hai bộ dữ liệu, ngân hàng mô phỏng. ULB là dữ liệu thật đã qua PCA, Sparkov là dữ liệu mô phỏng (999 thẻ). Ngân hàng ở cả hai đều được tạo bằng chia Dirichlet, […] | – | – |
| 197 | Đoạn xóa | Giao thức Sparkov khác ULB ở hai điểm. min_legit = 5 000 (làm phân vùng ở α = 1 ít lệch hơn) và trần 100 epoch cho MLP baseline (ULB: 30), nên mốc “tự train” […] | – | – |
| 198 | Đoạn xóa | Tinh chỉnh không đối xứng và hai lần tinh chỉnh. FedAvg đã chọn cấu hình, MLP tập trung và cục bộ chưa tinh chỉnh. Cấu hình DP được tinh chỉnh lần thứ hai sau […] | – | – |
| 199 | Đoạn xóa | DP. Kế toán RDP là cận trên (PRV thấp hơn khoảng 7–8 %); nhiễu sinh bằng bộ sinh có seed nên không dùng cho triển khai thật; nhiều ô vẫn đang tăng ở vòng 300 […] | – | – |
| 200 | Đoạn xóa | E5 không có DP, và hai mốc “tự train” khác nhau. Shapley chưa tính với DP nên E5 và E6 chưa nối với nhau (chuyển khoản theo Shapley trong E6 vẫn dùng số giả). […] | – | – |
| 201 | Đoạn xóa | AUPRC không cộng được. Tổng v({i}) qua 5 ngân hàng là 3,35–3,64, hơn 4 lần v(N), nên lõi của trò chơi rỗng; phần thưởng của ba quy tắc chỉ nên đọc là tỉ trọng […] | – | – |
| 202 | Đoạn xóa | Mô hình động lực là giả định. c(ε; k) và mốc chuẩn hóa ε = 16 là lựa chọn của nhóm, không đo từ dữ liệu, và kết luận về việc ngân hàng chọn DP phụ thuộc trực […] | – | – |
| 203 | Đoạn xóa | Free-rider chỉ theo nghĩa lỏng. Nhóm free-rider và under_rewarded được chia theo lợi ích và đóng góp leave-one-out so với trung vị, mỗi nhóm chỉ có 3–5 cặp […] | – | – |
| 204 | Đoạn xóa | Nhãn ngân hàng không ổn định. bank_id không phải cùng một ngân hàng qua các hạt giống (mỗi hạt giống chia lại), nên không được trung bình theo bank_id; muốn mô […] | – | – |
| 205 | Đoạn xóa | E4 là tấn công yếu. Chỉ dùng ngưỡng loss và biến thể hiệu chỉnh theo lớp, không dùng shadow model hay LiRA [23], không dùng các cập nhật theo vòng; kẻ tấn công […] | – | – |
| 206 | Đoạn xóa | Phạm vi của threat model. Chưa xét tấn công đầu độc, ngân hàng độc hại, hay thông đồng (mục 3.2). | – | – |
| 207 | Đoạn xóa | Còn thiếu so với kế hoạch: E2, E4–E6 trên dữ liệu thứ hai. Nếu không kịp, giữ nguyên các dòng hạn chế ở trên thay vì bỏ im lặng. | – | – |

### 0. Tổng quan và việc cần xác nhận

Ghi rõ bản này đổi mốc tự train và thêm thí nghiệm bổ sung; sửa trạng thái Sparkov.

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 6 | Câu/cụm từ | Chưa có: E2, E4–E6 trên dữ liệu thứ hai (Sparkov mới có E1 và E3); đừng điền ước lượng. | Sparkov đã có E1–E4 và E6; chưa có E5, LiRA và canary trên bộ này, đừng điền ước lượng. | docs/EXT_REPORT.md |
| 4 | Ô bảng (31/12–02/01 / cột 4) | Xong bản nháp; E2, E4–E6 chưa chạy trên dataset 2 | Xong bản nháp; 29/12 đã thêm E2, E4, E6 trên Sparkov; E5 chưa chạy | docs/EXT_REPORT.md |

### 11. Việc còn lại về trích dẫn

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 238 | Câu/cụm từ | hiện danh sách có 26 mục | hiện danh sách có 28 mục (29/12 đã thêm [27] và [28] về chi phí nghiệp vụ) | – |

### 10. Tài liệu tham khảo

| # | Loại | Cũ | Mới | Nguồn |
|---|---|---|---|---|
| 234 | Đoạn thêm mới | – | [27] A. Correa Bahnsen, A. Stojanovic, D. Aouada, B. Ottersten. Cost sensitive credit card fraud detection using Bayes minimum risk. In Proc. 12th International Conference on Machine Learning and Applications (ICMLA 2013), IEEE, pp. 333–338. […] | – |
| 234 | Đoạn thêm mới | – | [28] S. Höppner, B. Baesens, W. Verbeke, T. Verdonck. Instance-dependent cost-sensitive learning for detecting transfer fraud. European Journal of Operational Research 297(1), 291–300, 2022. doi:10.1016/j.ejor.2021.05.028. arXiv:2005.02488. | – |
