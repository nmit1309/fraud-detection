# Thí nghiệm bổ sung (A–J)

> Sinh bằng `python scripts/make_ext_report.py` từ `results/`; không sửa tay. Quy tắc được ghi trước khi chạy: [EXT_PROTOCOL.md](EXT_PROTOCOL.md) (A–C), [EXT_PROTOCOL_2.md](EXT_PROTOCOL_2.md) (D–G), [EXT_PROTOCOL_3.md](EXT_PROTOCOL_3.md) (H), [EXT_PROTOCOL_4.md](EXT_PROTOCOL_4.md) (I, J). Mọi so sánh đã đăng ký đều có trong báo cáo này, kể cả các kết quả bất lợi.

## Tóm tắt

**Làm mạnh kết luận cũ**

1. Với 10 hạt giống trên ULB, FedAvg hơn MLP local ở cả ba mức α (p Holm đều < 0,05). Bản 5 hạt giống chưa có ý nghĩa ở α = 0,1.
2. FedAvg hơn XGBoost local ở α = 100 (+0,022, p Holm 0,026) và α = 0,1 (+0,080, p Holm 0,012); ở α = 1 vẫn chưa (p Holm 0,091). Riêng 5 hạt giống mới cho hiệu cùng dấu nhưng tự nó chưa có ý nghĩa ở mức nào.
3. μ = 0,01 được chọn lại trên hạt giống tách riêng. FedProx hơn XGBoost local ở cả ba mức α, và 5 hạt giống mới tự nó cũng cho kết quả này. FedProx hơn FedAvg có ý nghĩa ở α = 1.
4. Đối chứng dương đạt: trên canary, tấn công loss phát hiện rò rỉ khi không DP (AUC 0,695), và DP đưa AUC xuống 0,536 (ε = 8), 0,517 (ε = 2). Clip-only không làm giảm có ý nghĩa. **Ngoại lệ:** với tấn công của máy chủ, kiểm định chính của phần H, mức giảm chưa đạt ý nghĩa (p Holm 0,052).

   Phần J xác nhận hướng này trên giao dịch thật cho kẻ tấn công chỉ thấy mô hình cuối: với ε = 8, LiRA trên nhóm gian lận giảm từ 0,590 xuống 0,531 (p Holm 0,002, 5 cách chia).

**Làm yếu hoặc bác kết luận cũ**

5. **Mô hình không DP có rò rỉ thành viên trên giao dịch thật.** LiRA cho AUC 0,590 trên giao dịch gian lận và 0,519 trên giao dịch hợp lệ, đều có ý nghĩa. Câu "không phát hiện rò rỉ" của E4 chỉ còn đúng cho tấn công loss trên mô hình cuối trong thiết lập của E4. Ở cách chia duy nhất có DP, ε = 8 gần như không làm yếu máy chủ + LiRA trên nhóm gian lận (AUC 0,596 → 0,589; chỉ mô tả). Phần J kiểm định điều này trên 5 cách chia với cấu hình DP mới và cho cùng kết quả: 0,578 → 0,577, p Holm 0,825. **Không được viết rằng DP bảo vệ giao dịch gian lận trước máy chủ.**
6. **XGBoost liên kết hơn FedAvg ở cả ba mức α trên cả hai bộ dữ liệu** (+0,038 đến +0,355 AUPRC). Khi không cần DP, MLP + FedAvg không phải lựa chọn tốt nhất cho dữ liệu này.
7. **Lợi ích AUPRC chưa chuyển thành lợi ích chi phí trên ULB.** Ở kiểm định chính không so sánh nào có ý nghĩa. Trên Sparkov, FedAvg còn tốn hơn XGBoost local ở α = 100 và 0,1.
8. **Trên Sparkov, FedProx cũng không hơn XGBoost local**, nên kết quả 2 và 3 không lặp lại ở bộ thứ hai.
9. Không mức ε hữu hạn nào có mức chi phí hòa vốn dương có ý nghĩa, ở cả bốn mức giá cảnh báo.
10. **Tinh chỉnh lại DP chưa đủ để FL có DP hơn tự train.** Cấu hình mới không ô nào hơn cấu hình cũ hay MLP local có ý nghĩa sau Holm. Ở α = 1 nó **kém XGBoost local có ý nghĩa** ở cả ba mức ε. Điểm được là ổn định hơn ở α = 0,1 (mô tả).

## A. Chọn lại μ của FedProx

AUPRC val gộp vòng cuối, trung bình hạt giống 97–99, α = 0,1: μ = 0,001: 0,800; μ = 0,01: 0,833; μ = 0,1: 0,795; μ = 1: 0,625. Vẫn chọn μ = 0,01, nên giữ nguyên các lần chạy FedProx hạt giống 0–4. Nguồn: `results/ext_mu_tune.csv`.

## B. Mười hạt giống (ULB, min20, không DP)

Phân tích chính là 10 hạt giống. "Lặp lại" chỉ dùng hạt giống 5–9, chưa ai nhìn thấy khi viết quy tắc. CI t 95 % theo hạt giống; Holm qua 3 mức α trong mỗi so sánh.

| So sánh | α | Hiệu, 10 hạt giống [CI 95 %] | p Holm | Hạt giống thắng | Cặp thắng | Hiệu, lặp lại (5–9) | p Holm | Hiệu, bản cũ (0–4) | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| FedAvg − MLP local | 100 | +0,062 [+0,052; +0,071] | < 0,001 | 10/10 | 50/50 | +0,061 | < 0,001 | +0,062 | 0,005 |
| FedAvg − MLP local | 1 | +0,055 [+0,038; +0,072] | < 0,001 | 10/10 | 43/50 | +0,043 | 0,010 | +0,066 | 0,009 |
| FedAvg − MLP local | 0,1 | +0,048 [+0,009; +0,088] | 0,023 | 7/10 | 37/50 | +0,041 | 0,218 | +0,056 | 0,081 |
| FedAvg − XGBoost local | 100 | +0,022 [+0,006; +0,038] | 0,026 | 8/10 | 28/50 | +0,017 | 0,224 | +0,027 | 0,197 |
| FedAvg − XGBoost local | 1 | +0,024 [−0,005; +0,054] | 0,091 | 6/10 | 26/50 | +0,020 | 0,311 | +0,028 | 0,243 |
| FedAvg − XGBoost local | 0,1 | +0,080 [+0,033; +0,128] | 0,012 | 9/10 | 28/50 | +0,087 | 0,224 | +0,074 | 0,129 |
| FedProx − MLP local | 100 | +0,063 [+0,053; +0,073] | < 0,001 | 10/10 | 50/50 | +0,066 | 0,001 | +0,061 | 0,002 |
| FedProx − MLP local | 1 | +0,086 [+0,070; +0,101] | < 0,001 | 10/10 | 49/50 | +0,081 | 0,001 | +0,090 | 0,003 |
| FedProx − MLP local | 0,1 | +0,086 [+0,058; +0,115] | < 0,001 | 10/10 | 47/50 | +0,087 | 0,004 | +0,086 | 0,019 |
| FedProx − XGBoost local | 100 | +0,024 [+0,009; +0,039] | 0,005 | 9/10 | 32/50 | +0,022 | 0,038 | +0,027 | 0,115 |
| FedProx − XGBoost local | 1 | +0,055 [+0,035; +0,076] | < 0,001 | 10/10 | 36/50 | +0,058 | 0,038 | +0,053 | 0,037 |
| FedProx − XGBoost local | 0,1 | +0,118 [+0,064; +0,173] | 0,002 | 9/10 | 35/50 | +0,133 | 0,038 | +0,104 | 0,115 |
| FedProx − FedAvg | 100 | +0,002 [−0,010; +0,013] | 0,727 | 8/10 | – | +0,005 | 0,458 | −0,001 | 0,933 |
| FedProx − FedAvg | 1 | +0,031 [+0,010; +0,052] | 0,028 | 9/10 | – | +0,037 | 0,044 | +0,024 | 0,636 |
| FedProx − FedAvg | 0,1 | +0,038 [+0,005; +0,071] | 0,060 | 8/10 | – | +0,046 | 0,237 | +0,030 | 0,636 |

- Mọi hiệu của phân tích lặp lại cùng dấu với phân tích chính.
- FedAvg − XGBoost local: phân tích chính chứa cả hạt giống 0–4 đã biết kết quả. Bằng chứng độc lập (5–9) cùng hướng nhưng chưa đủ mạnh. Khi viết bài phải nêu cả hai.
- Holm chỉ hiệu chỉnh trong từng so sánh, không qua cả năm so sánh.
- Test toàn cục vẫn chỉ có 95 ca gian lận; thêm hạt giống không khắc phục được điều đó.

Nguồn: `results/ext_fl_vs_local.csv`. E3, E5, E6 trên ULB vẫn dùng 5 hạt giống.

## C và H. Canary: đối chứng dương, ba mức kẻ tấn công

α = 1, cấu hình E3 v2, 500 canary (giao dịch hợp lệ bị lật nhãn) mỗi bên, 5 hạt giống, 1 epoch cục bộ (chạy thử hạt giống 97 đạt AUC 0,711 ≥ 0,60). Hiệu so với không DP, Holm qua ba mức.

| Kẻ tấn công | Mức | AUC [CI 95 %] | p so với 0,5 | TPR ở FPR 1 % | Hiệu so với không DP [CI 95 %] | p Holm | ε thực nghiệm lớn nhất |
|---|---|---|---|---|---|---|---|
| người ngoài (mô hình cuối) | không DP | 0,695 [0,641; 0,750] | < 0,001 | 0,175 | – | – | – |
| người ngoài (mô hình cuối) | clip-only | 0,678 [0,649; 0,707] | < 0,001 | 0,145 | −0,017 [−0,048; +0,013] | 0,192 | – |
| người ngoài (mô hình cuối) | ε = 8 | 0,536 [0,512; 0,559] | 0,013 | 0,016 | −0,160 [−0,213; −0,107] | 0,003 | 0,29 |
| người ngoài (mô hình cuối) | ε = 2 | 0,517 [0,493; 0,542] | 0,117 | 0,015 | −0,178 [−0,237; −0,119] | 0,003 | 0,19 |
| ngân hàng tham gia (mọi mô hình toàn cục) | không DP | 0,677 [0,633; 0,721] | < 0,001 | 0,137 | – | – | – |
| ngân hàng tham gia (mọi mô hình toàn cục) | clip-only | 0,661 [0,637; 0,686] | < 0,001 | 0,122 | −0,016 [−0,037; +0,005] | 0,097 | – |
| ngân hàng tham gia (mọi mô hình toàn cục) | ε = 8 | 0,523 [0,502; 0,544] | 0,038 | 0,016 | −0,154 [−0,212; −0,097] | 0,005 | 0,24 |
| ngân hàng tham gia (mọi mô hình toàn cục) | ε = 2 | 0,505 [0,481; 0,529] | 0,586 | 0,017 | −0,172 [−0,234; −0,110] | 0,005 | 0,20 |
| máy chủ (mọi bản cập nhật) | không DP | 0,554 [0,528; 0,581] | 0,004 | 0,022 | – | – | – |
| máy chủ (mọi bản cập nhật) | clip-only | 0,558 [0,536; 0,579] | 0,002 | 0,020 | +0,003 [−0,004; +0,010] | 0,268 | – |
| máy chủ (mọi bản cập nhật) | ε = 8 | 0,519 [0,508; 0,531] | 0,009 | 0,018 | −0,035 [−0,063; −0,008] | 0,052 | 0,19 |
| máy chủ (mọi bản cập nhật) | ε = 2 | 0,514 [0,505; 0,524] | 0,014 | 0,017 | −0,040 [−0,068; −0,012] | 0,052 | 0,31 |

- Kiểm định chính của phần C (tấn công loss trên mô hình cuối): đạt cả hai câu hỏi. Rò rỉ được phát hiện khi không DP, và ε = 8, ε = 2 làm giảm AUC có ý nghĩa.
- Kiểm định chính của phần H (tấn công `server`): **chỉ đạt một nửa.** Rò rỉ được phát hiện khi không DP (AUC 0,554), nhưng mức giảm nhờ DP chưa có ý nghĩa sau Holm (p Holm 0,052 ở ε = 8, 0,052 ở ε = 2). Tấn công này vốn yếu trên canary nên còn ít chỗ để giảm.
- Ở ε = 8, tấn công vẫn nhỉnh hơn đoán mò (0,536, CI trên 0,5): DP giảm mạnh chứ không xoá hết rò rỉ trên canary.
- Trái với dự đoán, điểm thô của `server` **yếu hơn** tấn công trên mô hình cuối ở canary. Thấy nhiều hơn không tự động giúp tấn công thô mạnh hơn.
- Vi phạm cận DP (Clopper–Pearson 95 %): 0 dòng, ở mọi mức tấn công.
- Canary là mẫu khó cố ý tạo ra. Kết quả cho biết tấn công và DP hoạt động; nó không đo mức rò rỉ của giao dịch thật. DP ở đây giảm rò rỉ chủ yếu nhờ nhiễu, vì clip-only không giảm có ý nghĩa.

Nguồn: `results/ext_canary_summary.csv`, `results/ext_canary_attacks_summary.csv`.

## D và H. LiRA trên giao dịch thật

ULB, α = 1, 300 vòng, 32 mô hình × 5 cách chia dữ liệu khi không DP. Đơn vị thống kê là cách chia (n = 5). ε = 8 chỉ chạy ở cách chia 0, nên phải so với cột không DP của đúng cách chia đó, và **chỉ mô tả**.

| Nhóm | Tấn công | AUC không DP [CI 95 %] | p Holm | TPR ở FPR 1 % | AUC không DP, cách chia 0 | AUC ε = 8, cách chia 0 | TPR ở FPR 1 %, ε = 8 |
|---|---|---|---|---|---|---|---|
| gian lận | loss, mô hình cuối (như E4) | 0,550 [0,540; 0,560] | < 0,001 | 0,016 | 0,562 | 0,507 | 0,022 |
| gian lận | LiRA, mô hình cuối | 0,590 [0,567; 0,612] | < 0,001 | 0,023 | 0,617 | 0,527 | 0,014 |
| gian lận | ngân hàng tham gia, thô | 0,547 [0,538; 0,556] | < 0,001 | 0,016 | 0,557 | 0,506 | 0,016 |
| gian lận | ngân hàng tham gia + LiRA | 0,611 [0,588; 0,634] | < 0,001 | 0,034 | 0,642 | 0,504 | 0,013 |
| gian lận | máy chủ, thô | 0,532 [0,520; 0,544] | 0,004 | 0,019 | 0,545 | 0,520 | 0,018 |
| gian lận | máy chủ + LiRA | 0,578 [0,563; 0,594] | < 0,001 | 0,031 | 0,596 | 0,589 | 0,023 |
| hợp lệ | loss, mô hình cuối (như E4) | 0,500 [0,500; 0,501] | 0,027 | 0,010 | 0,500 | 0,500 | 0,010 |
| hợp lệ | LiRA, mô hình cuối | 0,519 [0,514; 0,524] | < 0,001 | 0,016 | 0,521 | 0,498 | 0,010 |
| hợp lệ | ngân hàng tham gia, thô | 0,500 [0,500; 0,501] | 0,288 | 0,010 | 0,501 | 0,500 | 0,010 |
| hợp lệ | ngân hàng tham gia + LiRA | 0,523 [0,514; 0,532] | 0,002 | 0,015 | 0,525 | 0,497 | 0,010 |
| hợp lệ | máy chủ, thô | 0,500 [0,500; 0,501] | 0,427 | 0,010 | 0,500 | 0,500 | 0,010 |
| hợp lệ | máy chủ + LiRA | 0,535 [0,527; 0,544] | < 0,001 | 0,017 | 0,535 | 0,515 | 0,012 |

- Kiểm định chính của D (LiRA) và H (`server` + LiRA) đều có ý nghĩa ở cả hai nhóm.
- Mức rò rỉ nhỏ: TPR ở FPR 1 % là 3,1 % (gian lận) và 1,7 % (hợp lệ) với `server` + LiRA, so với 1 % khi đoán mò. Nhóm gian lận bị lộ nhiều hơn.
- Ngay cả tấn công loss cũng có ý nghĩa trên nhóm gian lận ở đây (0,550). E4 cho ước lượng gần như vậy (0,542) nhưng CI rộng; thiết kế này trung bình 32 mục tiêu mỗi cách chia nên chính xác hơn.
- Với ε = 8 (mô tả, không kiểm định), AUC của các tấn công nằm trong 0,497–0,589. So cùng cách chia, năm trong sáu tấn công trên nhóm gian lận yếu đi; LiRA trên mô hình cuối từ 0,617 xuống 0,527.
- **Kết quả bất lợi:** máy chủ + LiRA trên nhóm gian lận gần như không đổi (0,596 → 0,589). Dữ liệu này không cho thấy ε = 8 bảo vệ giao dịch gian lận trước máy chủ. Một cách chia chưa đủ để kết luận theo hướng nào; điều này không trái với cận DP, vì ε = 8 cho phép AUC cao hơn thế nhiều.
- Giới hạn: mỗi mô hình mục tiêu train trên một nửa dữ liệu, và kẻ tấn công biết phân phối lẫn cấu hình train.

Nguồn: `results/ext2_lira.csv`, `results/ext2_lira_summary.csv`.

## E. Chi phí nghiệp vụ

Tỉ lệ tiết kiệm = 1 − (tiền gian lận bỏ sót + 2,50 × số cảnh báo) / tổng tiền gian lận. Mức 2,50 lấy từ Bahnsen và cộng sự (2013), **không phải số đo của ngân hàng trong bài**. Kiểm định chính: mỗi ngân hàng chọn ngưỡng trên val của mình. Hai cột cuối là độ nhạy, trong đó FL chọn ngưỡng trên val gộp.

| Bộ | So sánh | α | FL | Mốc | Hiệu [CI 95 %] | p Holm | Hiệu, val gộp | p Holm |
|---|---|---|---|---|---|---|---|---|
| ULB | FedAvg − MLP local | 100 | 0,551 | 0,545 | +0,006 [−0,068; +0,080] | 0,861 | +0,128 | 0,002 |
| ULB | FedAvg − MLP local | 1 | 0,541 | 0,280 | +0,260 [−0,042; +0,563] | 0,249 | +0,362 | 0,053 |
| ULB | FedAvg − MLP local | 0,1 | −0,631 | −0,147 | −0,484 [−1,389; +0,421] | 0,514 | +0,768 | 0,069 |
| ULB | FedAvg − XGBoost local | 100 | 0,551 | 0,524 | +0,027 [−0,036; +0,091] | 0,706 | +0,150 | < 0,001 |
| ULB | FedAvg − XGBoost local | 1 | 0,541 | 0,218 | +0,323 [+0,007; +0,639] | 0,138 | +0,425 | 0,027 |
| ULB | FedAvg − XGBoost local | 0,1 | −0,631 | −0,217 | −0,414 [−1,403; +0,574] | 0,706 | +0,838 | 0,105 |
| ULB | XGBoost liên kết − MLP local | 100 | 0,582 | 0,545 | +0,036 [+0,003; +0,070] | 0,106 | +0,113 | < 0,001 |
| ULB | XGBoost liên kết − MLP local | 1 | 0,407 | 0,280 | +0,126 [−0,143; +0,396] | 0,633 | +0,389 | 0,035 |
| ULB | XGBoost liên kết − MLP local | 0,1 | 0,023 | −0,147 | +0,170 [−0,500; +0,840] | 0,633 | +0,778 | 0,065 |
| ULB | XGBoost liên kết − XGBoost local | 100 | 0,582 | 0,524 | +0,058 [+0,011; +0,105] | 0,065 | +0,135 | < 0,001 |
| ULB | XGBoost liên kết − XGBoost local | 1 | 0,407 | 0,218 | +0,189 [−0,041; +0,419] | 0,191 | +0,452 | 0,012 |
| ULB | XGBoost liên kết − XGBoost local | 0,1 | 0,023 | −0,217 | +0,239 [−0,657; +1,136] | 0,561 | +0,847 | 0,101 |
| Sparkov | FedAvg − MLP local | 100 | 0,894 | 0,830 | +0,064 [+0,044; +0,083] | 0,003 | +0,088 | < 0,001 |
| Sparkov | FedAvg − MLP local | 1 | 0,781 | 0,767 | +0,014 [−0,086; +0,114] | 0,711 | +0,080 | 0,059 |
| Sparkov | FedAvg − MLP local | 0,1 | 0,496 | 0,574 | −0,078 [−0,217; +0,060] | 0,385 | +0,130 | 0,049 |
| Sparkov | FedAvg − XGBoost local | 100 | 0,894 | 0,935 | −0,041 [−0,069; −0,013] | 0,030 | −0,017 | 0,290 |
| Sparkov | FedAvg − XGBoost local | 1 | 0,781 | 0,881 | −0,100 [−0,253; +0,053] | 0,145 | −0,034 | 0,536 |
| Sparkov | FedAvg − XGBoost local | 0,1 | 0,496 | 0,791 | −0,295 [−0,432; −0,157] | 0,012 | −0,086 | 0,310 |
| Sparkov | XGBoost liên kết − MLP local | 100 | 0,949 | 0,830 | +0,118 [+0,104; +0,133] | < 0,001 | +0,135 | < 0,001 |
| Sparkov | XGBoost liên kết − MLP local | 1 | 0,912 | 0,767 | +0,146 [+0,118; +0,174] | < 0,001 | +0,200 | < 0,001 |
| Sparkov | XGBoost liên kết − MLP local | 0,1 | 0,786 | 0,574 | +0,211 [+0,080; +0,343] | 0,011 | +0,374 | < 0,001 |
| Sparkov | XGBoost liên kết − XGBoost local | 100 | 0,949 | 0,935 | +0,013 [+0,000; +0,027] | 0,163 | +0,030 | 0,002 |
| Sparkov | XGBoost liên kết − XGBoost local | 1 | 0,912 | 0,881 | +0,032 [−0,020; +0,084] | 0,329 | +0,086 | 0,012 |
| Sparkov | XGBoost liên kết − XGBoost local | 0,1 | 0,786 | 0,791 | −0,005 [−0,021; +0,011] | 0,427 | +0,157 | 0,065 |

- ULB: không so sánh nào có ý nghĩa ở kiểm định chính. Ở α = 0,1, một số ngân hàng chọn ngưỡng quá thấp từ val ít ca gian lận, nên chi phí dao động rất mạnh.
- Khi FL chọn ngưỡng trên val gộp, nhiều so sánh có ý nghĩa. Đây là độ nhạy, không thay kiểm định chính: mốc local không có val gộp, nên hai bên không dùng cùng lượng dữ liệu để chọn ngưỡng.
- Sparkov: FedAvg tốn hơn XGBoost local ở α = 100 và 0,1. XGBoost liên kết hơn MLP local ở mọi α nhưng không hơn XGBoost local.

**Chi phí riêng tư hòa vốn** (tiền tiết kiệm thêm nhờ FL có DP trên 10 000 giao dịch, hạt giống 0–4):

| Bộ | α | Mức | So với MLP local [CI 95 %] | So với XGBoost local [CI 95 %] |
|---|---|---|---|---|
| ULB | 1 | ε = 8 | +318 [−781; +1417] | +385 [−196; +966] |
| ULB | 1 | ε = 4 | +264 [−885; +1412] | +330 [−130; +790] |
| ULB | 1 | ε = 2 | +370 [−601; +1342] | +437 [−267; +1141] |
| ULB | 0,1 | ε = 8 | −1340 [−3536; +856] | −1298 [−3326; +730] |
| ULB | 0,1 | ε = 4 | −2727 [−7033; +1578] | −2686 [−6907; +1536] |
| ULB | 0,1 | ε = 2 | −4474 [−9033; +86] | −4432 [−8937; +73] |
| Sparkov | 1 | ε = 8 | −2204 [−4238; −171] | −5535 [−6251; −4819] |
| Sparkov | 1 | ε = 4 | −4869 [−7902; −1835] | −8199 [−10466; −5933] |
| Sparkov | 1 | ε = 2 | −7475 [−11102; −3848] | −10805 [−13560; −8051] |
| Sparkov | 0,1 | ε = 8 | −7511 [−12337; −2685] | −13842 [−19899; −7786] |
| Sparkov | 0,1 | ε = 4 | −9572 [−14250; −4894] | −15904 [−22177; −9631] |
| Sparkov | 0,1 | ε = 2 | −11351 [−15050; −7651] | −17683 [−23060; −12306] |

Không ô ε hữu hạn nào có CI nằm trên 0, ở cả bốn mức giá cảnh báo (0/144). Ở ULB, α = 1, ε = 8, ước lượng là +318 và +385 euro nhưng CI chứa 0. Trên Sparkov mọi ô đều âm có ý nghĩa: ngân hàng lỗ khi dùng FL có DP ngay cả khi rủi ro riêng tư không tốn gì.

Nguồn: `results/cost_compare.csv`, `results/cost_breakeven.csv`.

## F. Sparkov: E2, E4, E6

**E2.** μ = 0,01 lại được chọn trên hạt giống 97–99. FedProx 300 vòng, hạt giống 0–4:

| So sánh | α | FL | Mốc | Hiệu [CI 95 %] | p | p Holm |
|---|---|---|---|---|---|---|
| FedProx − MLP local | 100 | 0,785 | 0,556 | +0,229 [+0,183; +0,275] | < 0,001 | < 0,001 |
| FedProx − MLP local | 1 | 0,729 | 0,453 | +0,276 [+0,227; +0,325] | < 0,001 | < 0,001 |
| FedProx − MLP local | 0,1 | 0,416 | 0,282 | +0,135 [−0,030; +0,299] | 0,086 | 0,086 |
| FedProx − XGBoost local | 100 | 0,785 | 0,771 | +0,014 [−0,008; +0,036] | 0,159 | 0,456 |
| FedProx − XGBoost local | 1 | 0,729 | 0,712 | +0,017 [−0,081; +0,114] | 0,657 | 0,657 |
| FedProx − XGBoost local | 0,1 | 0,416 | 0,559 | −0,143 [−0,368; +0,082] | 0,152 | 0,456 |
| FedProx − FedAvg | 100 | 0,785 | 0,786 | −0,001 [−0,035; +0,033] | 0,955 | 0,955 |
| FedProx − FedAvg | 1 | 0,729 | 0,654 | +0,075 [+0,004; +0,146] | 0,044 | 0,131 |
| FedProx − FedAvg | 0,1 | 0,416 | 0,324 | +0,092 [−0,024; +0,208] | 0,093 | 0,185 |
| Tổng hợp đều − MLP local | 0,1 | 0,403 | 0,282 | +0,121 [+0,022; +0,221] | 0,028 | 0,028 |
| Tổng hợp đều − XGBoost local | 0,1 | 0,403 | 0,559 | −0,156 [−0,320; +0,008] | 0,058 | 0,058 |
| Tổng hợp đều − FedAvg | 0,1 | 0,403 | 0,324 | +0,079 [−0,128; +0,286] | 0,350 | 0,350 |

FedProx hơn MLP local ở α = 100 và 1, nhưng không phát hiện được lợi ích có ý nghĩa thống kê so với XGBoost local hay FedAvg ở mức α nào.

**E4.** Tấn công loss trên checkpoint E3 Sparkov: không dòng nào khác 0,5 sau Holm, 0 vi phạm cận DP. Chưa chạy LiRA trên Sparkov, nên theo kết quả phần D không được viết "không rò rỉ".

**E6.** Số cặp tham gia, chi phí tuyến tính:

| α | k | Mốc MLP local | Mốc XGBoost local |
|---|---|---|---|
| 1 | 0,00 | 23/25 | 7/25 |
| 1 | 0,05 | 20/25 | 5/25 |
| 1 | 0,10 | 19/25 | 3/25 |
| 1 | 0,20 | 9/25 | 1/25 |
| 0,1 | 0,00 | 16/25 | 4/25 |
| 0,1 | 0,05 | 11/25 | 3/25 |
| 0,1 | 0,10 | 9/25 | 3/25 |
| 0,1 | 0,20 | 6/25 | 1/25 |

Không cặp nào chọn một ε hữu hạn, với cả hai mốc, mọi k và cả ba dạng chi phí. Trên ULB, DP còn được chọn ở k ≥ 0,1; kết quả đó không lặp lại trên Sparkov. E5 trên Sparkov không chạy (480 liên minh × 300 vòng), nên không có phần free-rider.

Nguồn: `results/ext2_sparkov_compare.csv`, `results/e4_sparkov_mia_summary.csv`, `results/e6_*_sparkov.csv`.

## G. XGBoost liên kết

Mỗi vòng mỗi ngân hàng dựng một cây, margin toàn cục cộng trung bình các cây theo số mẫu. Siêu tham số lấy nguyên từ XGBoost của E1, không tinh chỉnh. ULB 10 hạt giống, Sparkov 5.

| Bộ | α | AUPRC | − XGBoost local (chính) | − FedAvg | − XGBoost gộp dữ liệu | Vòng 600 − XGBoost local |
|---|---|---|---|---|---|---|
| ULB | 100 | 0,847 ± 0,004 | +0,061 [+0,050; +0,071], p Holm < 0,001 | +0,038 [+0,030; +0,047], p Holm < 0,001 | −0,001 [−0,004; +0,002], p Holm 0,517 | +0,054, p Holm < 0,001 |
| ULB | 1 | 0,841 ± 0,005 | +0,084 [+0,061; +0,108], p Holm < 0,001 | +0,060 [+0,042; +0,078], p Holm < 0,001 | −0,007 [−0,011; −0,002], p Holm 0,014 | +0,078, p Holm < 0,001 |
| ULB | 0,1 | 0,824 ± 0,012 | +0,161 [+0,104; +0,219], p Holm < 0,001 | +0,081 [+0,055; +0,107], p Holm < 0,001 | −0,025 [−0,035; −0,015], p Holm 0,001 | +0,145, p Holm < 0,001 |
| Sparkov | 100 | 0,826 ± 0,018 | +0,055 [+0,032; +0,077], p Holm 0,005 | +0,040 [+0,013; +0,067], p Holm 0,030 | −0,069 [−0,086; −0,053], p Holm < 0,001 | +0,055, p Holm 0,005 |
| Sparkov | 1 | 0,832 ± 0,019 | +0,120 [+0,087; +0,153], p Holm 0,002 | +0,178 [+0,030; +0,326], p Holm 0,030 | −0,059 [−0,084; −0,035], p Holm 0,005 | +0,119, p Holm 0,002 |
| Sparkov | 0,1 | 0,679 ± 0,161 | +0,120 [−0,046; +0,285], p Holm 0,115 | +0,355 [+0,226; +0,483], p Holm 0,005 | −0,215 [−0,420; −0,010], p Holm 0,044 | +0,075, p Holm 0,389 |

- Hơn XGBoost local ở 5/6 ô; ngoại lệ là Sparkov α = 0,1, nơi CI rất rộng.
- Ở ULB α = 100 không phân biệt được với XGBoost gộp dữ liệu; ở các ô còn lại thấp hơn.
- Dừng sớm theo val **gộp**, trong khi XGBoost local dừng sớm theo val của riêng ngân hàng. Bản vòng 600 không dùng val vẫn giữ kết luận.
- **Không có DP.** Cây gửi đi có thể lộ thông tin, nên đây là so sánh độ chính xác, không phải riêng tư.

Nguồn: `results/ext2_fedxgb.csv`, `results/ext2_fedxgb_compare.csv`.

## I. Tinh chỉnh lại DP

Cấu hình v3: mọi ngân hàng dùng chung tỉ lệ lấy mẫu q = 0,1, 100 vòng, C = 3, δ = 1e-6. Bộ tối ưu và lr chọn theo val gộp (α = 1, ε = 2, hạt giống 97–99). Đợt này được thiết kế **sau khi đã thấy kết quả v2**, nên là cải tiến có chủ đích, không phải thử nghiệm mù. **v2 vẫn là bản chính của bài**, vì E4, E6, canary và chi phí dùng mô hình v2.

**Tinh chỉnh.** AUPRC val, vòng cuối / trung bình 25 vòng cuối:

| Bộ tối ưu | lr | Vòng cuối | Trung bình 25 vòng |
|---|---|---|---|
| Adam | 0,001 | 0,140 | 0,107 |
| Adam | 0,003 | 0,619 | 0,540 |
| Adam | 0,01 | 0,763 | 0,760 |
| SGD | 0,3 | 0,756 | 0,746 |
| SGD | 1 | 0,795 | 0,792 |
| SGD | 3 | 0,781 | 0,771 |

Chọn SGD, lr = 1, mô hình vòng cuối (0,795; ngưỡng đi tiếp 0,764; v2 đạt 0,754). Lấy trung bình mô hình không giúp ở ứng viên nào.

**Đánh giá.** Hai so sánh chính: với v2 (hạt giống 0–4) và với MLP local (hạt giống 0–9). Holm qua 6 ô trong mỗi so sánh.

| α | ε | AUPRC, v2 → v3 (0–4) | v3 − v2 [CI 95 %] | p Holm | v3 − MLP local [CI 95 %] | p Holm | v3 − XGBoost local [CI 95 %] | p Holm | v3 − MLP local (5–9) | p Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 0,719 → 0,714 | −0,004 [−0,026; +0,017] | 0,680 | −0,006 [−0,016; +0,004] | 0,561 | −0,036 [−0,056; −0,016] | 0,010 | −0,010 | 0,408 |
| 1 | 4 | 0,701 → 0,712 | +0,011 [−0,010; +0,031] | 0,680 | −0,011 [−0,023; +0,000] | 0,196 | −0,041 [−0,057; −0,026] | < 0,001 | −0,018 | 0,221 |
| 1 | 2 | 0,683 → 0,705 | +0,022 [−0,001; +0,046] | 0,297 | −0,027 [−0,047; −0,007] | 0,081 | −0,057 [−0,071; −0,043] | < 0,001 | −0,042 | 0,178 |
| 0,1 | 8 | 0,594 → 0,711 | +0,117 [−0,101; +0,335] | 0,680 | +0,023 [+0,005; +0,041] | 0,087 | +0,055 [−0,008; +0,119] | 0,242 | +0,021 | 0,063 |
| 0,1 | 4 | 0,515 → 0,708 | +0,194 [−0,128; +0,515] | 0,680 | +0,010 [−0,012; +0,031] | 0,561 | +0,042 [−0,019; +0,102] | 0,307 | −0,004 | 0,635 |
| 0,1 | 2 | 0,217 → 0,675 | +0,458 [+0,111; +0,804] | 0,129 | −0,065 [−0,167; +0,038] | 0,561 | −0,033 [−0,117; +0,051] | 0,403 | −0,119 | 0,452 |

- Không ô nào có v3 hơn v2 có ý nghĩa sau Holm, nên không được viết "v3 tốt hơn v2". Ở α = 1, ε = 8, v3 còn thấp hơn một chút.
- Mô tả: ở α = 0,1, AUPRC thấp nhất qua hạt giống 0–4 và ba mức ε là 0,003 với v2 và 0,597 với v3. v3 không có lần sụp nào trong 60 lần chạy, nhưng một hạt giống mới (9, ε = 2) chỉ đạt 0,236.
- Không ô nào khác MLP local có ý nghĩa sau Holm. Gần nhất là α = 0,1, ε = 8: +0,023, hơn ở 9/10 hạt giống, p Holm 0,087.
- **Kết quả bất lợi:** ở α = 1, v3 kém XGBoost local có ý nghĩa ở cả ba mức ε.
- E6 và vòng lặp tham gia dùng mô hình v2. Vòng lặp được chạy thêm với v3 như một phân tích bổ sung: ở α = 0,1, k = 0, liên minh cũng tan rã ở 28/30 cặp (hạt giống, ε) (`docs/E6_LOOP_V3_REPORT.md`).

Nguồn: `results/ext3_dp_tune.csv`, `results/ext3_dp_runs.csv`, `results/ext3_dp_compare.csv`.

## J. LiRA có DP trên năm cách chia

Cấu hình v3, ε = 8, α = 1, 32 mô hình × 5 cách chia, cùng mặt nạ với phần D. Đơn vị thống kê là cách chia (n = 5). Kiểm định chính là hai dòng có p Holm; các dòng khác là phụ, chưa hiệu chỉnh.

| Nhóm | Tấn công | AUC không DP | AUC ε = 8 [CI 95 %] | Hiệu [CI 95 %] | p | p Holm |
|---|---|---|---|---|---|---|
| gian lận | loss, mô hình cuối (như E4) | 0,550 | 0,505 [0,504; 0,506] | −0,045 [−0,055; −0,035] | < 0,001 | – |
| gian lận | LiRA, mô hình cuối | 0,590 | 0,531 [0,522; 0,539] | −0,059 [−0,077; −0,040] | < 0,001 | 0,002 |
| gian lận | ngân hàng tham gia, thô | 0,547 | 0,505 [0,502; 0,507] | −0,042 [−0,052; −0,032] | < 0,001 | – |
| gian lận | ngân hàng tham gia + LiRA | 0,611 | 0,524 [0,513; 0,535] | −0,087 [−0,109; −0,065] | < 0,001 | – |
| gian lận | máy chủ, thô | 0,532 | 0,524 [0,510; 0,538] | −0,008 [−0,025; +0,009] | 0,274 | – |
| gian lận | máy chủ + LiRA | 0,578 | 0,577 [0,555; 0,598] | −0,001 [−0,018; +0,015] | 0,825 | 0,825 |
| hợp lệ | loss, mô hình cuối (như E4) | 0,500 | 0,500 [0,500; 0,500] | +0,000 [+0,000; +0,000] | 0,309 | – |
| hợp lệ | LiRA, mô hình cuối | 0,519 | 0,502 [0,499; 0,505] | −0,017 [−0,023; −0,010] | 0,002 | – |
| hợp lệ | ngân hàng tham gia, thô | 0,500 | 0,500 [0,500; 0,501] | +0,000 [−0,001; +0,001] | 0,415 | – |
| hợp lệ | ngân hàng tham gia + LiRA | 0,523 | 0,502 [0,498; 0,505] | −0,021 [−0,032; −0,011] | 0,005 | – |
| hợp lệ | máy chủ, thô | 0,500 | 0,500 [0,500; 0,501] | +0,000 [+0,000; +0,000] | 0,989 | – |
| hợp lệ | máy chủ + LiRA | 0,535 | 0,509 [0,506; 0,512] | −0,026 [−0,036; −0,016] | 0,002 | – |

- **DP có tác dụng với kẻ tấn công chỉ thấy mô hình cuối:** LiRA trên nhóm gian lận giảm có ý nghĩa, dù chưa về 0,5 (CI vẫn trên 0,5).
- **Không phát hiện được tác dụng trước máy chủ trên nhóm gian lận:** hiệu −0,001, CI hẹp quanh 0. Trên giao dịch hợp lệ, cùng tấn công này có yếu đi (0,535 → 0,509; phụ).
- Điều này không trái với cận DP: ε = 8 cho phép AUC cao hơn thế nhiều.
- **Giới hạn:** mô hình không DP train 300 vòng, v3 train 100 vòng với SGD. Hiệu trả lời "cấu hình có DP rò rỉ ít hơn cấu hình không DP của bài hay không", **không tách được** tác dụng của nhiễu với tác dụng của cách train.

Nguồn: `results/ext3_dp_lira.csv`, `results/ext3_dp_lira_summary.csv`.

## Điểm lệch so với quy tắc và ghi chú khi chạy

- Mã XGBoost liên kết được viết lại cho nhanh sau khi 11/45 lần đã chạy xong. Ngày 29/12 đã chạy lại cả 11 lần đó bằng mã mới: AUPRC, vòng tốt nhất và vòng dừng trùng tuyệt đối với CSV.
- Các phần canary và LiRA có DP bị ngắt ngày 28/12 khi tắt máy và chạy tiếp ngày 29/12 với cùng mã và cấu hình; lần chạy dở được chạy lại từ đầu.
- Phần I bị dừng ngày 29/12 sau 31/60 lần chạy vì hết bộ nhớ ảo. 29 lần còn lại chạy với mỗi lần một tiến trình riêng và 6 tiến trình cùng lúc; 31 dòng đã lưu giữ nguyên. Thay đổi này chỉ ở cách chia tiến trình.
- Bốn file quy tắc không đổi từ lúc chốt (đối chiếu SHA-256 ngày 29/12).

## Tái tạo

```powershell
$env:PYTHONIOENCODING = "utf-8"
python src/run_ext.py --jobs 3        # A, B (FedProx), C
python src/run_ext2.py --jobs 6       # D, F (E2), G
python src/run_cost.py --jobs 4       # E
python src/run_ext3.py --jobs 6       # I, J
python src/report_ext.py
python src/report_ext2.py
python src/report_ext3.py
python scripts/make_ext_report.py
```

FedAvg và mốc local hạt giống 5–9: `run_e1.py` với `configs/e1_ext.yaml`, `configs/e1_local_ep100_ext.yaml`, `configs/e1_central_ext.yaml`. E4 và E6 trên Sparkov: `run_e4.py`, `run_e6.py` với `configs/e4_sparkov.yaml`, `configs/e6_sparkov.yaml`. Không đặt `OMP_NUM_THREADS`: XGBoost nhạy với số luồng.
