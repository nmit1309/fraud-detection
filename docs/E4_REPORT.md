# E4: Tấn công suy luận thành viên (membership inference, MIA) lên mô hình E3 v2

> **Đọc kèm (29/12/2026):** kết luận "không phát hiện rò rỉ" dưới đây chỉ đúng cho tấn công loss trên mô hình cuối. Với tấn công mạnh hơn (LiRA, ULB, α = 1), mô hình không DP **có** rò rỉ đo được: AUC 0,590 trên giao dịch gian lận, 0,519 trên giao dịch hợp lệ, đều có ý nghĩa. Đối chứng dương bằng canary cũng đã có: AUC 0,695 khi không DP, 0,536 ở ε = 8. Chi tiết: [EXT_REPORT.md](EXT_REPORT.md), phần C, D, H. Số liệu E4 không đổi.

### Tóm tắt cho Chóc

1. Với tấn công ngưỡng loss, mô hình toàn cục cuối cùng gần như không để lộ việc một **giao dịch hợp lệ** có nằm trong dữ liệu train hay không. Điều này đúng ở mọi mức, kể cả khi không có DP: AUC tấn công từ 0,498 đến 0,501, và ở FPR 1 % thì TPR cũng chỉ khoảng 1 %, ngang đoán mò.
2. **Mẫu gian lận có xu hướng dễ bị tấn công hơn mẫu hợp lệ.** Khi không có DP (300 vòng), AUC trên mẫu gian lận là 0,54 ở α = 1 và 0,57 ở α = 0,1, cao hơn mẫu hợp lệ ở 4/5 seed và ở 17–18/25 cặp (ngân hàng, seed). Tuy vậy, mỗi lần chạy chỉ có khoảng 57 mẫu gian lận mỗi bên, nên **không phát hiện được khác biệt có ý nghĩa thống kê**: CI 95 % của hiệu đều chứa 0.
3. DP kéo AUC tấn công trên mẫu gian lận về gần 0,5. **Từ ε ≤ 1, trung bình nằm trong khoảng 0,5 ± 0,013 ở cả hai α.** Ở ε = 2 vẫn còn 0,52–0,53. Ở mọi ε hữu hạn, số cặp mà mẫu gian lận dễ bị tấn công hơn giảm xuống 11–15/25. Clip-only không làm giảm AUC.
4. Không có điểm nào trên đường ROC vượt cận lý thuyết TPR ≤ e^ε·FPR + δ (δ = 1e-6) một cách có ý nghĩa thống kê. Cận dưới thực nghiệm của ε cao nhất chỉ là 0,65 (ở ε = 8), tức tấn công còn rất xa cận.
5. Đây là các tấn công yếu: không dùng shadow model hay LiRA, và kẻ tấn công chỉ có mô hình cuối. Vì vậy kết quả là **cận dưới** của rủi ro thật. Khi viết bài, ghi "tấn công dựa trên loss không phát hiện được rò rỉ thành viên có ý nghĩa thống kê", không viết "mô hình không rò rỉ", và nêu kèm kết quả LiRA ở trên.

## Mô hình đe doạ

- **Kẻ tấn công có**: mô hình toàn cục ở **vòng cuối** (300 vòng, đúng mô hình được báo cáo trong E3 v2), và toàn quyền truy cập trọng số. Đó có thể là server tổng hợp, hoặc bất kỳ bên nào nhận mô hình sau khi train xong. Ngoài ra họ có một bản ghi giao dịch (x, y) **kèm nhãn**.
- **Mục tiêu**: đoán xem (x, y) có nằm trong tập train của một ngân hàng hay không.
- **Không có**: các bản cập nhật theo từng vòng của từng ngân hàng, các mô hình trung gian, shadow model, hay dữ liệu tham chiếu để hiệu chỉnh theo từng mẫu. Một server FL thật nhìn thấy mọi bản cập nhật của từng client ở mọi vòng, nên mạnh hơn mô hình đe doạ ở đây. Đảm bảo DP (accountant cộng dồn qua mọi vòng) vẫn bao phủ kẻ tấn công mạnh đó, nhưng phép đo thực nghiệm trong E4 thì không.
- Đơn vị riêng tư là **một giao dịch** (DP mức mẫu), khớp với đảm bảo của E3.

## Thiết lập

- **Mô hình**: 80 checkpoint vòng cuối trong `checkpoints/e3_v2/`. Không train lại. Lưới chính: {không DP 300 vòng, clip-only, ε = 8, 4, 2, 1, 0,5} × α ∈ {1; 0,1} × seed 0–4, tức 70 checkpoint. Thêm mốc không DP 100 vòng (FedAvg E1, 10 checkpoint) chỉ để đối chiếu. Biến thể `min20`, δ = 1e-6.
- **Tập đánh giá** cho mỗi (lần chạy, ngân hàng b):
  - thành viên: mẫu ngẫu nhiên không lặp từ **train của b**, tái tạo bằng `bank_data(config)` lưu trong checkpoint;
  - không thành viên: **test riêng của b**, cùng phân phối (cùng phép chia ngẫu nhiên train/val/test trong ngân hàng) và chưa từng được dùng để train;
  - **cân bằng theo từng nhãn**: với nhãn c, lấy n_c = min(#train_c, #test_c) mẫu mỗi bên. Seed lấy mẫu là (4000, seed, b), nên mọi mức ε có cùng (α, seed) dùng **chung** một tập đánh giá.
  - Số mẫu: **gian lận**: 3–45 mỗi bên cho mỗi ngân hàng (trung vị 7), **56–58 mỗi bên** khi gộp 5 ngân hàng. **Hợp lệ**: 33 991–33 993 mỗi bên khi gộp. Số mẫu gian lận bị giới hạn bởi số ca gian lận trong test của từng ngân hàng (15 % dữ liệu của ngân hàng).
- **Tấn công** (điểm cao nghĩa là đoán "thành viên"):
  - (a) **ngưỡng loss** (Yeom et al. 2018): điểm = −loss, với loss là BCE của mô hình trên (x, y).
  - (b) **ngưỡng loss hiệu chỉnh theo lớp**: chuẩn hoá loss trong từng nhãn bằng hạng (ECDF) trong tập đánh giá của nhãn đó ở từng ngân hàng, rồi lấy điểm = −hạng. Cách này không dùng nhãn thành viên. Trong **một** nhãn, phép biến đổi này đơn điệu nên cho đúng cùng ROC như (a), vì vậy (b) chỉ được báo cáo cho nhóm "mọi mẫu". Chọn hạng thay vì z-score vì loss của mẫu hợp lệ có đuôi rất nặng: phần lớn gần 0, một số ít lên tới vài đơn vị.
  - Chi tiết kỹ thuật: ở float32, khoảng 99 % loss của mẫu hợp lệ tràn dưới thành đúng 0 (một phần vẫn bằng 0 cả ở float64). Khi đó các điểm bằng nhau hàng loạt, và tấn công yếu đi một cách giả tạo (ở smoke, TPR@1 % bằng 0). Vì BCE = softplus(−m), với m = (2y − 1)·logit, là cùng một hàm giảm của m cho cả hai nhãn, nên xếp theo m cho đúng thứ hạng của −loss mà không bị tràn dưới. Mọi điểm tấn công được tính qua m, ở float64 (`src/mia.py`).
- **Chỉ số**: AUC của tấn công; TPR tại FPR = 1 % và 0,1 % (chỉ tính khi số không thành viên × FPR ≥ 1, nên **không có** cho nhóm gian lận, vì mỗi bên chỉ khoảng 57 mẫu); advantage = max(TPR − FPR). Có hai phạm vi: **pooled** (gộp 5 ngân hàng, bản chính) và **bank** (từng ngân hàng, số phụ vì số mẫu gian lận quá nhỏ). Số trong bảng là mean ± std qua 5 seed; CI là CI t 95 % qua seed (4 bậc tự do), như E3.

## Kết quả (pooled, mean ± std qua 5 seed)

AUPRC là AUPRC test toàn cục ở vòng cuối của E3 v2. "Mọi mẫu" là tấn công hiệu chỉnh theo lớp trên gian lận + hợp lệ. Cột eps_lb là cận dưới thực nghiệm lớn nhất của ε (xem mục Kiểm tra cận DP), lấy trên mọi nhóm và tấn công.

**α = 1**

| mức | AUPRC (E3 v2) | AUC gian lận (loss) | AUC hợp lệ (loss) | AUC mọi mẫu (hiệu chỉnh) | TPR@FPR 1 % (mọi mẫu) | TPR@FPR 0,1 % (mọi mẫu) | advantage gian lận | advantage mọi mẫu | eps_lb lớn nhất |
|---|---|---|---|---|---|---|---|---|---|
| không DP 100 vòng (E1) | 0,782 ± 0,020 | 0,534 ± 0,045 | 0,4986 ± 0,0027 | 0,4987 ± 0,0027 | 0,0094 | 0,0011 | 0,126 | 0,0032 | — |
| không DP 300 vòng | 0,766 ± 0,012 | 0,542 ± 0,055 | 0,4982 ± 0,0030 | 0,4983 ± 0,0030 | 0,0098 | 0,0010 | 0,161 | 0,0037 | — |
| clip-only | 0,756 ± 0,022 | 0,555 ± 0,060 | 0,4981 ± 0,0028 | 0,4982 ± 0,0028 | 0,0096 | 0,0009 | 0,175 | 0,0034 | — |
| ε = 8 | 0,719 ± 0,012 | 0,518 ± 0,054 | 0,4984 ± 0,0025 | 0,4985 ± 0,0025 | 0,0096 | 0,0010 | 0,119 | 0,0037 | 0,54 |
| ε = 4 | 0,701 ± 0,014 | 0,518 ± 0,051 | 0,4984 ± 0,0024 | 0,4985 ± 0,0024 | 0,0094 | 0,0009 | 0,122 | 0,0036 | 0,37 |
| ε = 2 | 0,683 ± 0,012 | 0,525 ± 0,075 | 0,4983 ± 0,0024 | 0,4984 ± 0,0024 | 0,0095 | 0,0010 | 0,150 | 0,0037 | 0,37 |
| ε = 1 | 0,535 ± 0,130 | 0,507 ± 0,056 | 0,4982 ± 0,0021 | 0,4982 ± 0,0021 | 0,0095 | 0,0010 | 0,115 | 0,0033 | 0,26 |
| ε = 0,5 | 0,092 ± 0,183 | 0,496 ± 0,030 | 0,4981 ± 0,0019 | 0,4981 ± 0,0019 | 0,0094 | 0,0009 | 0,094 | 0,0029 | 0,17 |

**α = 0,1**

| mức | AUPRC (E3 v2) | AUC gian lận (loss) | AUC hợp lệ (loss) | AUC mọi mẫu (hiệu chỉnh) | TPR@FPR 1 % (mọi mẫu) | TPR@FPR 0,1 % (mọi mẫu) | advantage gian lận | advantage mọi mẫu | eps_lb lớn nhất |
|---|---|---|---|---|---|---|---|---|---|
| không DP 100 vòng (E1) | 0,741 ± 0,034 | 0,567 ± 0,113 | 0,5013 ± 0,0026 | 0,5014 ± 0,0026 | 0,0096 | 0,0008 | 0,190 | 0,0078 | — |
| không DP 300 vòng | 0,741 ± 0,036 | 0,569 ± 0,101 | 0,5006 ± 0,0023 | 0,5007 ± 0,0022 | 0,0098 | 0,0009 | 0,215 | 0,0064 | — |
| clip-only | 0,722 ± 0,043 | 0,558 ± 0,096 | 0,5001 ± 0,0021 | 0,5002 ± 0,0021 | 0,0095 | 0,0009 | 0,197 | 0,0047 | — |
| ε = 8 | 0,594 ± 0,188 | 0,545 ± 0,095 | 0,5003 ± 0,0014 | 0,5004 ± 0,0014 | 0,0093 | 0,0008 | 0,148 | 0,0048 | 0,65 |
| ε = 4 | 0,515 ± 0,266 | 0,539 ± 0,085 | 0,5001 ± 0,0015 | 0,5001 ± 0,0016 | 0,0092 | 0,0008 | 0,151 | 0,0047 | 0,35 |
| ε = 2 | 0,217 ± 0,305 | 0,522 ± 0,059 | 0,4999 ± 0,0014 | 0,4999 ± 0,0015 | 0,0091 | 0,0008 | 0,155 | 0,0047 | 0,10 |
| ε = 1 | 0,118 ± 0,262 | 0,488 ± 0,100 | 0,4999 ± 0,0015 | 0,4998 ± 0,0016 | 0,0092 | 0,0008 | 0,113 | 0,0050 | 0,04 |
| ε = 0,5 | 0,001 ± 0,000 | 0,505 ± 0,097 | 0,5000 ± 0,0018 | 0,5000 ± 0,0018 | 0,0093 | 0,0009 | 0,130 | 0,0051 | 0,03 |

Cách đọc:
- **Mẫu hợp lệ**: AUC từ 0,498 đến 0,501, TPR@1 % ≈ 0,0095, TPR@0,1 % ≈ 0,0009, tức ngang đoán mò ở mọi mức, **kể cả khi không có DP**. CI 95 % qua seed đều chứa 0,5 (`results/e4_mia_summary.csv`, cột `ci_contains_0.5`). Sai số chuẩn của AUC dưới giả thuyết "đoán mò" là 0,0022. Lý do hợp lý: MLP nhỏ (khoảng 4 nghìn tham số) train trên hàng trăm nghìn mẫu hợp lệ thì không học thuộc từng mẫu.
- **Advantage của nhóm gian lận** (0,09–0,22) trông lớn, nhưng chủ yếu là nhiễu do mẫu nhỏ: mô phỏng với 57 mẫu mỗi bên và một tấn công ngẫu nhiên cho max(TPR − FPR) có trung vị 0,105, và 90 % rơi trong khoảng 0,02–0,23. Vì vậy hãy so advantage giữa các mức, đừng đọc nó như một con số tuyệt đối.
- Tấn công hiệu chỉnh theo lớp **không** mạnh hơn tấn công loss trên nhóm "mọi mẫu", vì nhóm này gồm hơn 99 % mẫu hợp lệ.
- Ở α = 0,1, ε ≤ 2 (và α = 1, ε = 0,5), mô hình gần như hỏng (AUPRC ≤ 0,22, nhiều seed sụp; xem E3). Ở đó AUC tấn công ≈ 0,5 không chứng tỏ gì nhiều về riêng tư: một mô hình không học được gì thì cũng không rò rỉ gì.

### Mẫu gian lận có dễ bị tấn công hơn mẫu hợp lệ không?

Hiệu AUC(gian lận) − AUC(hợp lệ), tấn công loss, pooled, ghép cặp theo (α, mức, seed) (`results/e4_fraud_vs_legit.csv`):

| α | mức | hiệu AUC | CI 95 % (t, 4 bậc tự do) | seed có gian lận > hợp lệ | cặp (ngân hàng, seed) có gian lận > hợp lệ |
|---|---|---|---|---|---|
| 1 | không DP 100 vòng | 0,035 ± 0,044 | [−0,019; 0,089] | 4/5 | 18/25 |
| 1 | không DP 300 vòng | 0,044 ± 0,053 | [−0,022; 0,110] | 4/5 | 17/25 |
| 1 | clip-only | 0,057 ± 0,058 | [−0,015; 0,130] | 4/5 | 18/25 |
| 1 | ε = 8 | 0,019 ± 0,054 | [−0,047; 0,086] | 4/5 | 14/25 |
| 1 | ε = 4 | 0,020 ± 0,050 | [−0,043; 0,082] | 4/5 | 14/25 |
| 1 | ε = 2 | 0,027 ± 0,075 | [−0,066; 0,119] | 4/5 | 14/25 |
| 1 | ε = 1 | 0,009 ± 0,056 | [−0,060; 0,078] | 3/5 | 12/25 |
| 1 | ε = 0,5 | −0,002 ± 0,030 | [−0,040; 0,036] | 2/5 | 15/25 |
| 0,1 | không DP 100 vòng | 0,066 ± 0,113 | [−0,075; 0,206] | 4/5 | 17/25 |
| 0,1 | không DP 300 vòng | 0,068 ± 0,102 | [−0,058; 0,195] | 4/5 | 18/25 |
| 0,1 | clip-only | 0,058 ± 0,097 | [−0,062; 0,179] | 4/5 | 14/25 |
| 0,1 | ε = 8 | 0,044 ± 0,095 | [−0,073; 0,162] | 3/5 | 14/25 |
| 0,1 | ε = 4 | 0,039 ± 0,085 | [−0,066; 0,145] | 3/5 | 14/25 |
| 0,1 | ε = 2 | 0,022 ± 0,059 | [−0,051; 0,094] | 3/5 | 14/25 |
| 0,1 | ε = 1 | −0,012 ± 0,099 | [−0,135; 0,112] | 3/5 | 11/25 |
| 0,1 | ε = 0,5 | 0,005 ± 0,097 | [−0,115; 0,125] | 4/5 | 15/25 |

**Trả lời**: có xu hướng, nhưng chưa có ý nghĩa thống kê. Khi không có DP, mẫu gian lận có AUC cao hơn ở 17–18/25 cặp (ngân hàng, seed), và hiệu trung bình là +0,04 (α = 1) và +0,07 (α = 0,1). Tuy vậy, mọi CI 95 % qua seed đều chứa 0, nên cách viết đúng là **"không phát hiện được khác biệt có ý nghĩa thống kê"**. Khi đã có nhiễu DP (mọi ε hữu hạn), số cặp giảm còn 11–15/25, tức gần mức 12,5/25 của đoán mò. Clip-only ở α = 1 vẫn còn 18/25, nhất quán với việc rủi ro giảm là nhờ nhiễu chứ không nhờ cắt gradient. Theo từng ngân hàng, AUC gian lận ở α = 0,1 khi không có DP trung bình 0,66 ± 0,21, nhưng mỗi ngân hàng chỉ có 3–45 mẫu gian lận mỗi bên, nên con số này chỉ để tham khảo (`results/e4_mia.csv`, `scope = bank`).

Cơ chế hợp lý: mỗi ngân hàng chỉ có vài chục ca gian lận, và mỗi ca được mô hình thấy 300 lần (một epoch mỗi vòng). Vì vậy loss train của mẫu gian lận thấp hơn rõ so với mẫu gian lận chưa thấy. Ví dụ: loss trung bình của thành viên so với không thành viên là 1,28 so với 2,27 ở α = 1, seed 0, không DP.

### Từ mức ε nào thì AUC tấn công về gần 0,5?

- **Mẫu hợp lệ / mọi mẫu**: ở **mọi mức**, kể cả không DP, AUC đã nằm trong khoảng 0,5 ± 0,002. DP không có gì để giảm ở đây.
- **Mẫu gian lận**: trung bình nằm trong khoảng **0,5 ± 0,013 từ ε ≤ 1** ở cả hai α (α = 1: 0,507 và 0,496; α = 0,1: 0,488 và 0,505). Ở ε = 2 vẫn còn 0,52–0,53, ở ε = 4–8 là 0,52–0,55. Lưu ý: kể cả khi không DP, CI 95 % qua seed vẫn chứa 0,5, nên mốc "ε ≤ 1" là theo **trung bình** chứ không phải một ngưỡng có ý nghĩa thống kê. Ở α = 0,1, ε ≤ 1 thì mô hình cũng đã hỏng (AUPRC ≤ 0,12).

## Kiểm tra cận DP

Với (ε, δ)-DP mức mẫu, mọi tấn công thoả TPR ≤ e^ε·FPR + δ và TNR ≤ e^ε·FNR + δ. Cận được kiểm tra với **ε thực tế** của accountant (`eps_actual` ≤ ε mục tiêu) của từng ngân hàng ở `scope = bank`, và với max_i ε_i ở `scope = pooled`. Cận gộp đúng vì mỗi ngân hàng có số thành viên bằng số không thành viên. δ = 1e-6. Áp dụng cận này cho MIA giả định trạng thái thành viên của từng bản ghi được quyết định ngẫu nhiên. Ở đây điều đó gần đúng, vì train/test của từng ngân hàng được chia ngẫu nhiên.

- **Điểm thô vượt cận**: có 4 802 điểm ROC (ở 873/1 200 dòng DP) nằm trên đường e^ε·FPR + δ nếu bỏ qua nhiễu lấy mẫu. Chúng đều ở vùng không đo được:
  - **FPR bằng 0 hoặc chỉ vài dương tính giả**: ở FPR = 0, cận là TPR ≤ δ = 1e-6, nên chỉ một thành viên có điểm cao nhất là đã "vượt", kể cả với một tấn công ngẫu nhiên.
  - **Nhóm gian lận chỉ khoảng 57 mẫu**: ví dụ ở α = 0,1, ε = 0,5, điểm thô vượt cận với FPR cao nhất có FPR ≈ 0,21.

  Mô phỏng một tấn công hoàn toàn ngẫu nhiên (57 mẫu mỗi bên, ε = 0,5) cũng cho điểm thô vượt cận ở 91 % số lần, nhưng không có vi phạm theo Clopper–Pearson (`tests/test_mia.py::test_dp_bound_check`).
- **Vi phạm có ý nghĩa thống kê**: một điểm chỉ được tính là vi phạm khi cận dưới Clopper–Pearson 95 % (một phía) của TPR (hoặc TNR) **và** cận trên của FPR (hoặc FNR) **vẫn** vượt cận. Từ đó suy ra eps_lb = max log((TPR_lo − δ) / FPR_hi), lấy trên mọi ngưỡng và cả hai phía. **Kết quả: 0/1 200 dòng DP vi phạm.** eps_lb − ε ≤ −0,22 ở mọi dòng; eps_lb lớn nhất là 0,65 (α = 0,1, ε = 8, nhóm gian lận). Không hiệu chỉnh đa so sánh qua các ngưỡng; điều này chỉ làm việc phát hiện vi phạm dễ hơn, nên kết luận "0 vi phạm" vẫn đứng vững.
- Hình ROC thang log, có vẽ đường cận: [figures/e4_roc_all.pdf](../figures/e4_roc_all.pdf) (hiệu chỉnh theo lớp, mọi mẫu) và [figures/e4_roc_fraud.pdf](../figures/e4_roc_fraud.pdf) (loss, chỉ gian lận). Mỗi đường là một seed. Chỉ vẽ phần FPR ≥ 1/n (n = số không thành viên), vì dưới mức đó ROC thực nghiệm không mang thông tin. Ở hình gian lận, vài đường ở ε = 1 và 0,5 chạm hoặc nhỉnh hơn đường cận gần FPR ≈ 1/57. Đó là nhiễu lấy mẫu, như phần kiểm tra Clopper–Pearson đã cho thấy.

## Hình

- **Hình 1** [figures/e4_eps_auc.pdf](../figures/e4_eps_auc.pdf): ε so với AUC tấn công (loss, gộp 5 ngân hàng), ô trái là gian lận, ô phải là hợp lệ, mỗi α một đường, mean ± std qua 5 seed.
- **Hình 2** [figures/e4_tradeoff.pdf](../figures/e4_tradeoff.pdf): AUPRC (E3 v2) so với AUC tấn công, mỗi điểm là một mức (không DP, clip-only, ε = 8 … 0,5), ô trái là tấn công trên mẫu gian lận, ô phải trên mẫu hợp lệ. Hai ô dùng chung trục, để thấy mẫu hợp lệ nằm sát 0,5 ở mọi mức. Số liệu: `results/e4_tradeoff.csv`.
- ROC có đường cận DP: `figures/e4_roc_all.*`, `figures/e4_roc_fraud.*`.

Đọc Hình 2 ở α = 1: đi từ không DP sang ε = 8 mất 0,05 AUPRC (0,766 → 0,719), và AUC tấn công trên mẫu gian lận giảm 0,02 (0,542 → 0,518), một mức nhỏ hơn nhiều so với std qua seed (0,05). Ở α = 0,1, ε = 8 mất 0,15 AUPRC, còn AUC tấn công trên mẫu gian lận giảm 0,02. Với tấn công yếu này, lợi ích riêng tư **đo được** của DP nhỏ hơn chi phí AUPRC. Điều đó không có nghĩa DP vô ích: đảm bảo DP áp cho mọi tấn công, kể cả các tấn công mạnh không đo ở đây (xem phần Hạn chế).

## Hạn chế (cũng ghi trong LIMITATIONS.md)

- Tấn công yếu: chỉ dùng ngưỡng loss và ngưỡng loss hiệu chỉnh theo lớp; không shadow model, không LiRA, không dùng cập nhật theo vòng. Kết quả là **cận dưới** của rủi ro thật.
- Số mẫu gian lận nhỏ (khoảng 57 mỗi bên khi gộp; 3–45 mỗi ngân hàng). Sai số chuẩn của AUC dưới giả thuyết đoán mò là 0,054, lớn hơn mọi hiệu quan sát được. TPR ở FPR thấp không tính được cho nhóm gian lận.
- 5 seed: CI t qua seed rộng. Các cặp (ngân hàng, seed) trong cùng một seed dùng chung một mô hình nên không độc lập; số cặp chỉ dùng để mô tả.
- Tham chiếu hiệu chỉnh theo lớp lấy từ chính tập đánh giá (không dùng nhãn thành viên). Một kẻ tấn công thật cần dữ liệu tham chiếu riêng.

## Tái tạo

```
$env:PYTHONIOENCODING = "utf-8"
python src/run_e4.py --smoke
python src/report_e4.py --smoke
python src/run_e4.py --jobs 8
python src/report_e4.py
```

- `src/run_e4.py` đọc `configs/e4.yaml` và mọi checkpoint `checkpoints/e3_v2/*.pt`. Nó kiểm tra checkpoint khớp `results/e3_v2_runs.csv` và δ = 1e-6, rồi ghi `results/e4_mia.csv` (1 920 dòng: lần chạy × scope × ngân hàng × nhóm × tấn công) và `results/e4_mia_roc.csv` (ROC pooled trên lưới FPR thang log).
- `src/report_e4.py` ghi `results/e4_mia_summary.csv`, `results/e4_fraud_vs_legit.csv`, `results/e4_tradeoff.csv` và các hình `figures/e4_*`.
- Tấn công và kiểm tra cận nằm trong `src/mia.py`, có test ở `tests/test_mia.py`.
- Thời gian: khoảng 1,5 phút với 8 tiến trình.
