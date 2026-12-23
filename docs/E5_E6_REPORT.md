# E5–E6: Giá trị Shapley, quy tắc chia thưởng và động lực tham gia

- **E5**: giá trị mọi liên minh (FedAvg, không DP), Shapley chính xác, so 3 quy tắc chia thưởng (chia đều, theo kích thước, Shapley).
- **E6**: ngân hàng có muốn tham gia FL không, khi phải trả chi phí riêng tư c(ε) và chọn được mức ε. Không train: dùng `gain_global` đã đo ở E3 v2.

Quy ước giống E1–E4: test toàn cục cố định (`split_seed=2026`), seed 0–4, `min20`, mô hình ở **vòng cuối**, chỉ số là AUPRC trên test toàn cục. Kết quả: `results/e5_*.csv`, `results/e6_*.csv`, hình `figures/e5_shapley.*`, `figures/e6_participation.*`. Mọi bảng dưới đây in được bằng `python scripts/report_e5_e6.py` (xem mục Tái tạo).

> **Đổi mốc local (23/12/2026).** `gain_global` (E2, E6) trước đây trừ MLP local **dừng sớm** (patience 5, tối đa 30 epoch). Bản đó có 5 ô sụp (AUPRC 0,001–0,015; α = 1: seed 0 ngân hàng 3; α = 0,1: seed 0 ngân hàng 0 và 1, seed 1 ngân hàng 0, seed 4 ngân hàng 0), làm lợi ích của FL bị thổi phồng. Mốc chính bây giờ là **MLP local 100 epoch cố định, lấy epoch cuối** (`results/e1_local_ep100_*.csv`). E5 **không train lại**: giá trị liên minh, Shapley và Gini giữ nguyên. Chỉ các số dùng `gain_global` hoặc MLP local thay đổi. ε, k, 3 dạng chi phí, `eps_cap` = 16 và quy tắc chia nhóm theo trung vị cũng giữ nguyên. Trước khi đổi mốc, E6 được chạy lại với mốc cũ (`--baseline earlystop`) và ra đúng số cũ (lệch 0,0 ở cả 6 file `e6_*.csv`). Bảng trước/sau nằm ở mục [Trước/sau khi đổi mốc local](#trướcsau-khi-đổi-mốc-local). Số cũ nằm trong các file `*_earlystop.csv`.

### Tóm tắt cho Chóc

**E5**
1. **Shapley gần như chia đều.** Gini của phần chia Shapley là 0,035 / 0,071 / 0,173 (α = 100 / 1 / 0,1), so với 0,054 / 0,361 / 0,545 khi chia theo kích thước. Chia theo kích thước dồn tới 93 % phần thưởng cho một ngân hàng rất lớn nhưng gần như toàn giao dịch hợp lệ; Shapley cho ngân hàng đó phần âm.
2. Lý do Shapley gần đều: v(∅) ≈ 0,0017, còn **một ngân hàng tự train đã đạt 0,67–0,73**. Hạng tử "vào liên minh đầu tiên" (trọng số 1/5) chiếm **88–90 % tổng Shapley**. Vì vậy Shapley chủ yếu đo "tự train được tốt đến đâu" (tương quan hạng với v({i}) là 0,72–0,88), chứ không đo phần đóng góp cho hợp tác.
3. **Phần lợi ích thật sự do hợp tác nhỏ.** v(N) trừ liên minh một ngân hàng tốt nhất: +0,044 ± 0,012 ở α = 100 (5/5 seed), +0,020 ± 0,018 ở α = 1 (4/5), và −0,005 ± 0,044 ở α = 0,1 (4/5; seed 0 là −0,083). Ở α ≤ 1 viết "không phát hiện được lợi ích có ý nghĩa thống kê so với ngân hàng tốt nhất tự train".
4. **v(S) không đơn điệu.** 18 % / 24 % / 40 % đóng góp biên (khi vào một liên minh khác rỗng) là âm; ở 6 / 6 / 10 trên 25 cặp (ngân hàng, seed), bỏ ngân hàng đó ra khỏi liên minh đủ 5 lại làm AUPRC tăng. Có đúng một Shapley âm (α = 0,1, seed 0, ngân hàng 147 873 mẫu, 14 ca gian lận), khớp một phần với giả thuyết "bị lấn át" của E2.
5. Tương quan hạng giữa Shapley và lợi ích nhận được (`gain_global` của E2, mốc MLP local 100 epoch) là −0,74 / −0,86 / −0,40 (α = 100 / 1 / 0,1; mốc cũ dừng sớm: −0,14 / −0,42 / +0,20). **Phần lớn tương quan này do cách tính, không phải bằng chứng về động lực tham gia.** Trong một seed, mọi ngân hàng nhận cùng một mô hình FL, nên `gain_global`_i = AUPRC_FL − MLP local_i và ρ(Shapley, `gain_global`) = −ρ(Shapley, MLP local), đúng tuyệt đối (đã kiểm tra: +0,74 / +0,86 / +0,40). Shapley lại chủ yếu là v({i})/5 (điểm 2; ρ(Shapley, v({i})) = 0,84 / 0,72 / 0,88), và v({i}) với MLP local cùng đo "ngân hàng tự train được bao nhiêu" (ρ = +0,70 / +0,72 / +0,36). Con số âm vì vậy chỉ nói lại rằng ngân hàng tự train mạnh thì có Shapley cao và lợi ích thấp. Không dùng nó làm lập luận cho cơ chế chuyển khoản. Với đóng góp leave-one-out (đã loại phần tự train): −0,02 / −0,16 / −0,42, **chưa kết luận được, dấu đổi theo mốc** (từ −0,66 đến +0,20 qua 6 mốc local, `results/e5_gain_correlation.csv`).

**E6** (mốc MLP local 100 epoch; số trong ngoặc là mốc cũ)
1. Không tính chi phí riêng tư (k = 0), số cặp (ngân hàng, seed) muốn tham gia đúng bằng số cặp `gain_global` > 0 của E3 v2: không DP 20/25 ở cả α = 1 và α = 0,1 (cũ 23 và 20); ε = 8 chỉ còn 12/25 và 7/25 (cũ 14 và 15); ε ≤ 1 tối đa 1/25 (như cũ).
2. Khi chi phí tối đa k ≤ 0,05 (AUPRC), **mọi ngân hàng tham gia đều chọn không DP**, ở cả 3 dạng chi phí (như cũ). Số tham gia giảm còn 12/25 (α = 1) và 11/25 (α = 0,1) ở k = 0,05 (cũ 14 và 16).
3. **DP chỉ được chọn khi k ≥ 0,1, và chủ yếu dưới chi phí tuyến tính** (như cũ): ở k ≥ 0,1, 18/22 lựa chọn của các cặp tham gia dưới dạng tuyến tính là một ε hữu hạn (ε = 2 hoặc 4), so với 7/26 dưới log và bão hoà. **Ngoại lệ** (DP được chọn dưới log hoặc bão hoà, đều là ε = 2; `results/e6_choice_pairs.csv`): α = 1, log: k = 0,1 (1 cặp) và k = 0,2 (2 cặp); α = 0,1, log: k = 0,2 (2 cặp) và k = 0,4 (1 cặp); α = 0,1, bão hoà: k = 0,2 (1 cặp). Ở k ≤ 0,05 không có cặp nào chọn DP, dưới cả 3 dạng và với cả 6 mốc local. Kết luận "ngân hàng sẽ tự chọn DP" vì vậy phụ thuộc vào dạng c(ε) giả định, không đến từ dữ liệu.
4. Khi k ≥ 0,2, chỉ còn 0–4/25 cặp tham gia (cũ 1–10). **Hiện vật cũ biến mất**: với mốc cũ, cặp duy nhất còn lại ở α = 1 (log, bão hoà) là ngân hàng có MLP local sụp (AUPRC 0,0009). Với mốc mới không còn ô sụp. Các cặp còn tham gia ở k = 0,2 là ngân hàng có MLP local thấp (0,50–0,66), không phải ô sụp.
5. Trong một seed, mọi ngân hàng nhận cùng một mô hình FL, nên quyết định chỉ phụ thuộc vào MLP local của ngân hàng tốt đến đâu. Ngân hàng ít ca gian lận được lợi nhiều hơn: tương quan hạng giữa `gain_global` (không DP, 300 vòng) và số ca gian lận là −0,60 (α = 1) và −0,35 (α = 0,1) (cũ −0,52 và −0,49).
6. **Độ nhạy theo mốc local** (mục [Độ nhạy](#độ-nhạy-theo-mốc-local)): với mốc mạnh hơn (XGBoost local, hoặc local chọn theo validation, tức mỗi ngân hàng chọn MLP 100 epoch hoặc XGBoost theo val của chính nó; mốc này kém XGBoost local ở α = 100 và α = 1 trong E1), chỉ 10/25 (α = 1) và 15/25 (α = 0,1) cặp được lợi kể cả khi không DP. Với ε = 8 chỉ còn 5–7/25. Với ep300 hoặc v({i}) của E5 thì 21–22/25.

## E5: giá trị liên minh và Shapley

### Thiết lập

- v(S) = `final_round_auprc` của FedAvg chỉ train trên các ngân hàng trong S, trên test toàn cục, vòng cuối (theo [HANDOFF_HUNG.md](HANDOFF_HUNG.md)). Không dùng `val_auprc` và không dùng AUPRC theo ngân hàng.
- Cấu hình FL lấy nguyên từ `configs/e1.yaml`: FedAvg, 100 vòng, 1 epoch cục bộ, Adam, lr = 1e-3, batch 512, **không DP**. `min20`, α ∈ {100; 1; 0,1}, seed 0–4.
- 32 liên minh (kể cả rỗng) × 5 seed × 3 α = **480 lần chạy** (`results/e5_coalitions.csv`). v(∅) = tỉ lệ gian lận của test toàn cục (0,0017).
- Shapley chính xác theo từng (α, seed), `src/shapley.py`. Kiểm tra tính hiệu quả: tổng Shapley = v(N) − v(∅) tới 1e-9 ở mọi ô.
- Ba quy tắc chia phần thưởng v(N) − v(∅): **chia đều** (1/5), **theo kích thước** (tỉ lệ `n_train`), **Shapley**.
- Kiểm tra chéo:
  - Shapley tính lại từ `e5_coalitions.csv` trùng `e5_shapley.csv` (lệch tối đa 8e-17);
  - v(N) trùng `final_round_auprc` của FedAvg E1 ở cả 15 ô (lệch tối đa 1,2e-8);
  - `n_train` trong `e5_bank_info.csv` trùng `e2_bank_gain.csv`.

### Giá trị liên minh theo kích thước

v(S) trung bình ± std trên mọi liên minh cùng kích thước và mọi seed (`results/e5_value_by_size.csv`):

| α | \|S\| = 1 | \|S\| = 2 | \|S\| = 3 | \|S\| = 4 | \|S\| = 5 (= FedAvg E1) |
|---|---|---|---|---|---|
| 100 | 0,728 ± 0,031 | 0,771 ± 0,022 | 0,790 ± 0,015 | 0,800 ± 0,015 | 0,806 ± 0,016 |
| 1 | 0,685 ± 0,070 | 0,728 ± 0,050 | 0,755 ± 0,033 | 0,771 ± 0,022 | 0,782 ± 0,020 |
| 0,1 | 0,670 ± 0,084 | 0,705 ± 0,077 | 0,707 ± 0,078 | 0,702 ± 0,115 | 0,741 ± 0,034 |

- Một ngân hàng đã đạt gần hết giá trị: bước từ ∅ (0,0017) lên |S| = 1 (+0,67 đến +0,73) lớn hơn ít nhất 15 lần mọi bước sau (≤ +0,044).
- Ở α = 0,1, |S| = 2 đến 4 đi ngang và rất phân tán. Có liên minh 4 ngân hàng chỉ đạt 0,28 (α = 0,1, seed 0, bỏ ngân hàng 1 ra).

### Lợi ích do hợp tác (so với ngân hàng tốt nhất tự train)

`results/e5_surplus.csv`. "Tốt nhất" và "trung bình" là v({i}) lớn nhất và trung bình qua 5 ngân hàng trong cùng seed.

| α | v(N) | v(N) − v({i}) tốt nhất | seed > 0 | v(N) − v({i}) trung bình | seed > 0 |
|---|---|---|---|---|---|
| 100 | 0,806 ± 0,016 | +0,044 ± 0,012 | 5/5 | +0,078 ± 0,016 | 5/5 |
| 1 | 0,782 ± 0,020 | +0,020 ± 0,018 | 4/5 | +0,098 ± 0,036 | 5/5 |
| 0,1 | 0,741 ± 0,034 | −0,005 ± 0,044 | 4/5 | +0,071 ± 0,043 | 5/5 |

Ở α = 0,1, seed 0 (cũng là seed có FedAvg thấp nhất ở E1/E2), ngân hàng 1 tự train đạt 0,771, còn cả 5 ngân hàng chỉ đạt 0,688. Bỏ seed 0 thì hiệu là +0,014 (4/4 seed > 0).

### Ba quy tắc chia thưởng

`results/e5_summary.csv`; Gini và tương quan hạng (Spearman) tính trong từng seed rồi lấy trung bình 5 seed.

| α | Gini: chia đều | Gini: theo kích thước | Gini: Shapley | Shapley lớn nhất − nhỏ nhất | ρ(Shapley, số ca gian lận) | ρ(Shapley, n_train) | Shapley nhỏ nhất | số Shapley < 0 |
|---|---|---|---|---|---|---|---|---|
| 100 | 0 | 0,054 | 0,035 | 0,029 | +0,31 | +0,08 | +0,139 | 0/25 |
| 1 | 0 | 0,361 | 0,071 | 0,058 | +0,48 | +0,02 | +0,083 | 0/25 |
| 0,1 | 0 | 0,545 | 0,173 | 0,146 | −0,12 | +0,16 | −0,024 | 1/25 |

Tỉ trọng mỗi ngân hàng nhận được (trên 25 cặp mỗi α):

| α | chia đều | theo kích thước | Shapley | \|Shapley − chia đều\| trung bình | \|Shapley − theo kích thước\| trung bình |
|---|---|---|---|---|---|
| 100 | 20 % | 15,7–25,6 % | 17,0–22,0 % | 0,009 | 0,016 |
| 1 | 20 % | 1,8–56,2 % | 11,0–26,7 % | 0,017 | 0,091 |
| 0,1 | 20 % | 0,6–93,1 % | −3,5–35,7 % | 0,037 | 0,156 |

Cách đọc:
- Hệ số Gini trong `src/run_e5.py` được tính trực tiếp trên giá trị Shapley thô (không cắt ngưỡng về $\ge 0$). Ở $\alpha = 0{,}1$ có 1/25 ô có Shapley âm (`−0,024`), nên giá trị `0,173` chỉ mang tính tham khảo vì Gini chuẩn giả định mọi phần tử không âm.
- Shapley gần chia đều hơn nhiều so với chia theo kích thước, và càng non-IID thì khoảng cách càng lớn. Trong hình [figures/e5_shapley.pdf](../figures/e5_shapley.pdf) (ô phải), các điểm Shapley nằm quanh 1/5 dù tỉ trọng train trải từ 0,6 % đến 93 %.
- Shapley không tăng theo kích thước (ρ ≈ 0). Ở α = 100 và 1, nó tăng theo số ca gian lận (ρ = 0,31 và 0,48). Ở α = 0,1 thì không (ρ = −0,12).
- Với 5 seed và 5 ngân hàng mỗi seed, mỗi tương quan hạng chỉ dựa trên 5 điểm, nên chỉ dùng để mô tả.

### Vì sao Shapley gần chia đều

Shapley của ngân hàng i là trung bình có trọng số của đóng góp biên v(C ∪ {i}) − v(C). Liên minh rỗng C = ∅ có trọng số 1/5, nên ta tách được:

φ_i = [v({i}) − v(∅)] / 5 + (phần còn lại).

`results/e5_decomposition.csv`, trung bình qua 25 cặp (ngân hàng, seed):

| α | Shapley trung bình | hạng tử [v({i}) − v(∅)]/5 | tỉ trọng hạng tử này trong tổng Shapley | ρ(Shapley, v({i})) |
|---|---|---|---|---|
| 100 | 0,161 | 0,145 | 90 % | 0,84 |
| 1 | 0,156 | 0,137 | 88 % | 0,72 |
| 0,1 | 0,148 | 0,134 | 90 % | 0,88 |

Vì một ngân hàng tự train đã đạt 0,67–0,73, và các ngân hàng không chênh nhau nhiều, khoảng 90 % Shapley là phần gần như bằng nhau "ai vào trước cũng mang lại ≈ 0,7". Phần còn lại, tức đóng góp cho hợp tác, chỉ khoảng 0,014–0,019 mỗi ngân hàng. Nếu bài báo muốn thưởng theo **đóng góp cho hợp tác**, nên cân nhắc lấy mốc v(∅) là mô hình tốt nhất tự train được thay vì điểm hằng. Đây là đề xuất, chưa chạy.

### Phụ lục: kiểm tra tính hợp lệ của Shapley (không train)

`scripts/e5_appendix.py` chỉ dùng lại 32 giá trị liên minh trong `results/e5_coalitions.csv`.

- **Người chơi vô dụng.** Thêm ngân hàng thứ 6 không góp gì (v(S ∪ {d}) = v(S)): Shapley của nó là đúng 0 ở 25/25 ô mỗi α, và phần của 5 ngân hàng còn lại không đổi. Chia đều cho nó 1/6 phần thưởng (0,12–0,13 AUPRC); chia theo kích thước cho nó 0 vì không có dữ liệu. Một ngân hàng có dữ liệu nhưng gửi lại mô hình toàn cục không phải người chơi vô dụng, vì FedAvg trọng số theo số mẫu bị làm loãng; trường hợp này chưa chạy.
- **Shapley Monte Carlo** (lấy mẫu hoán vị, 200 lần lặp mỗi mức) so với bản chính xác: sai số tuyệt đối trung bình 0,09 với 5 hoán vị, 0,03 với 50 và 0,01 với 500, tức 60 %, 20 % và 6 % của Shapley trung bình. Sai số lớn vì đóng góp biên ở đầu hoán vị (≈ 0,7) lớn hơn nhiều so với các vị trí sau (≈ 0,02). Với 5 ngân hàng, bản chính xác chỉ cần 32 liên minh, nên Monte Carlo chỉ có ích khi số ngân hàng lớn.
- Kết quả: `results/e5_appendix_dummy.csv`, `results/e5_appendix_montecarlo.csv`.

### Phụ lục: kiểm chứng tiên đề và xấp xỉ Monte Carlo cho Shapley (không train)

`scripts/e5_appendix.py` tái sử dụng trực tiếp 32 giá trị liên minh trong `results/e5_coalitions.csv`.

- **Kiểm chứng người chơi vô dụng (null-player check).** Thêm ngân hàng thứ 6 không đóng góp ($v(S \cup \{d\}) = v(S)$): Shapley của ngân hàng này bằng đúng `0` ở 5/5 seed cho mỗi $\alpha$ (15/15 ô), và giá trị Shapley của 5 ngân hàng gốc giữ nguyên tuyệt đối (`0,0`) ở 25/25 ô mỗi $\alpha$. Ngược lại, quy tắc chia đều vẫn cấp cho nó $1/6$ phần thưởng (trung bình `0,123` ở $\alpha = 0{,}1$, `0,130` ở $\alpha = 1$, và `0,134` ở $\alpha = 100$); chia theo kích thước cho `0` chỉ khi nó không có dữ liệu. Phép thử này xác nhận tính đúng đắn của cài đặt theo tiên đề Shapley, không thay thế cho kịch bản free-rider thực tế: một ngân hàng có dữ liệu ($n_d > 0$) nhưng gửi lại mô hình toàn cục vừa làm loãng cập nhật FedAvg trọng số theo số mẫu (khiến Shapley có thể âm), vừa vẫn nhận phần thưởng theo kích thước.
- **Shapley Monte Carlo ngây thơ** (lấy mẫu hoán vị **có hoàn lại**, 200 lần lặp mỗi mức, lưới $M \in \{5, 10, 20, 50, 100, 500\}$) so với Shapley chính xác — sai số tuyệt đối trung bình (AUPRC) và theo % phần Shapley trung bình:

| Số hoán vị ($M$) | $\alpha = 0{,}1$ | $\alpha = 1$ | $\alpha = 100$ |
| :--- | :---: | :---: | :---: |
| 5 | 0,0924 (62,7 %) | 0,0927 (59,4 %) | 0,0965 (60,0 %) |
| 50 | 0,0301 (20,4 %) | 0,0304 (19,5 %) | 0,0325 (20,2 %) |
| 500 | 0,0095 (6,4 %) | 0,0095 (6,1 %) | 0,0101 (6,3 %) |

Phương sai lớn bắt nguồn từ đóng góp biên ở vị trí đầu hoán vị ($\approx 0{,}7$) cao hơn hẳn các vị trí sau ($\approx 0{,}02$). Ngay cả khi $M = 500$ vượt quá tổng số $5! = 120$ hoán vị, lấy mẫu có hoàn lại ngây thơ vẫn còn sai số ~6 % (giảm theo $O(1/\sqrt{M})$). Với 5 ngân hàng, bản chính xác chỉ cần 32 liên minh nên vượt trội hoàn toàn; khi mở rộng sang số ngân hàng $N$ lớn hơn, sai số tương đối của MC ngây thơ tăng theo $\sqrt{N/M}$, nên cần các biến thể giảm phương sai (như lấy mẫu phân tầng theo kích thước liên minh) thay vì MC ngây thơ.
- Kết quả: `results/e5_appendix_dummy.csv`, `results/e5_appendix_montecarlo.csv`.

### Đóng góp biên âm

| α | tỉ lệ đóng góp biên âm (C ≠ ∅, 375 giá trị) | bỏ ra khỏi liên minh đủ 5 làm AUPRC tăng | khoảng đóng góp khi vào cuối (leave-one-out) |
|---|---|---|---|
| 100 | 18,1 % | 6/25 | −0,016 đến +0,026 |
| 1 | 24,0 % | 6/25 | −0,012 đến +0,058 |
| 0,1 | 39,5 % | 10/25 | −0,043 đến +0,410 |

Trường hợp Shapley âm duy nhất (α = 0,1, seed 0):

| ngân hàng | n_train | ca gian lận | v({i}) | Shapley | chia đều | theo kích thước | leave-one-out | `gain_global` (E2, mốc mới) | `gain_global` (E2, mốc cũ) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 428 | 17 | 0,713 | 0,154 | 0,137 | 0,006 | +0,082 | −0,043 | +0,687 (ô sụp) |
| 1 | 1 297 | 42 | 0,771 | 0,245 | 0,137 | 0,006 | +0,410 | −0,040 | +0,673 (ô sụp) |
| 2 | 7 134 | 14 | 0,739 | 0,163 | 0,137 | 0,031 | +0,121 | +0,031 | +0,090 |
| 3 | 147 873 | 14 | 0,452 | **−0,024** | 0,137 | **0,639** | −0,038 | +0,010 | −0,068 |
| 4 | 1 149 | 177 | 0,698 | 0,148 | 0,137 | 0,005 | +0,146 | −0,047 | −0,054 |

Ngân hàng 3 chiếm 93 % dữ liệu train nhưng chỉ có 14 ca gian lận. Với FedAvg trọng số theo số mẫu, nó kéo mô hình chung về phía giao dịch hợp lệ: thêm nó vào liên minh 4 ngân hàng còn lại làm AUPRC giảm 0,038. Chia theo kích thước cho nó 0,639, tức 93 % phần thưởng; Shapley cho nó phần âm. Điều này khớp với giả thuyết "bị lấn át" ở E2, nhưng chỉ là một ô. (Các cột E5 không đổi khi đổi mốc. Với mốc mới, 3/5 ngân hàng của seed này có `gain_global` < 0; lợi ích +0,67–0,69 của ngân hàng 0 và 1 trước đây là do MLP local cũ sụp.)

### Đóng góp và lợi ích nhận được

Mốc local = MLP local 100 epoch (E1, `results/e1_local_ep100_runs.csv`); `gain_global` là của E2 (FedAvg 100 vòng). Số trong ngoặc là mốc cũ (dừng sớm). Các mốc khác: `results/e5_gain_correlation.csv`.

| α | ρ(Shapley, `gain_global`) | ρ(leave-one-out, `gain_global`) | ρ(v({i}), MLP local) | v({i}) − MLP local (trung bình) |
|---|---|---|---|---|
| 100 | −0,74 (−0,14) | −0,02 (+0,08) | +0,70 (+0,28) | −0,016 (+0,027) |
| 1 | −0,86 (−0,42) | −0,16 (+0,06) | +0,72 (+0,34) | −0,032 (+0,011) |
| 0,1 | −0,40 (+0,20) | −0,42 (+0,10) | +0,36 (−0,22) | −0,016 (+0,122) |

- **Tương quan Shapley–`gain_global` phần lớn do cách tính, không coi là bằng chứng về động lực.** Trong một seed, mọi ngân hàng nhận cùng một mô hình FL (AUPRC_FL như nhau), nên `gain_global`_i = AUPRC_FL − MLP local_i và ρ(Shapley, `gain_global`) = −ρ(Shapley, MLP local) đúng tuyệt đối. Shapley chủ yếu là v({i})/5 (mục trên; ρ(Shapley, v({i})) = 0,84 / 0,72 / 0,88), còn v({i}) và MLP local tương quan +0,70 / +0,72 / +0,36. Ngân hàng tự train mạnh vì vậy *theo cách tính* vừa có Shapley cao vừa có lợi ích thấp. Với mốc v({i}) của E5, tương quan là −0,84 / −0,72 / −0,88, tức gần −ρ(Shapley, v({i})). Không dùng tương quan này để lập luận cần chuyển khoản giữa ngân hàng (U_i có thành phần t_i trong `src/utility.py`, nhưng phần này chưa nối với số thật).
- **Leave-one-out: chưa kết luận được, dấu đổi theo mốc.** Với đóng góp leave-one-out (đã loại phần tự train), ρ = −0,02 / −0,16 / −0,42 với mốc chính; qua 6 mốc local, ρ nằm trong khoảng −0,66 đến +0,20, và dấu ở α = 0,1 đổi theo mốc: −0,22 với ep300, +0,20 với XGBoost local, +0,02 với local chọn theo validation, −0,66 với v({i}) (`results/e5_gain_correlation.csv`). Đẳng thức trên cũng áp cho leave-one-out: ρ(LOO, `gain_global`) = −ρ(LOO, MLP local).
- **Hai mốc "tự train" gần nhau hơn.** v({i}) (FedAvg một ngân hàng, 100 vòng) và MLP local mới (100 epoch, không dừng sớm) cùng kiến trúc và cùng số bước. MLP local mới cao hơn v({i}) 0,016 / 0,032 / 0,016. Theo chẩn đoán của `fix/local-baseline`, khác biệt này phù hợp với việc FedAvg tạo Adam mới mỗi vòng: khi reset Adam mỗi epoch, độ lệch còn +0,0002 / −0,0000 / +0,0064. Trước đây, với mốc dừng sớm, v({i}) cao hơn MLP local 0,12 ở α = 0,1 và thứ hạng ngược chiều (ρ = −0,22). Phần lớn chênh lệch đó đến từ 5 ô sụp.

## E6: động lực tham gia theo ε và chi phí riêng tư

### Thiết lập

- Với mỗi (α, seed, ngân hàng) và mỗi lựa chọn ε ∈ {0,5; 1; 2; 4; 8; ∞}:

  U = `gain_global`(ε) − c(ε; k).

  `gain_global`(ε) lấy từ `results/e3_v2_bank_gain.csv`: AUPRC test toàn cục của FedAvg + DP (E3 v2: 300 vòng, C = 3, lr = 1e-3, δ = 1e-6) trừ AUPRC test toàn cục của MLP local 100 epoch (mốc chính từ 23/12/2026; mốc cũ dừng sớm: `results/e3_v2_bank_gain_earlystop.csv`). ε = ∞ là FedAvg không DP với **cùng cấu hình 300 vòng** (`off_same_cfg`), không phải FedAvg E1 100 vòng.
- `gain_own` (cột thêm trong cùng file): như trên nhưng trên test **riêng** của ngân hàng. Chỉ để **mô tả**: test riêng rất nhiễu (ít ca gian lận), nên không dùng để chia nhóm hay quyết định tham gia.
- Ngân hàng tham gia nếu có ít nhất một ε với U > 0, và chọn ε có U lớn nhất. Không tham gia thì U = 0.
- **Chi phí riêng tư** c(ε; k) (`src/privacy_cost.py`): tăng theo ε, c(0) = 0, và c = k ở mốc `eps_cap` = 16. Mốc này lớn hơn ε lớn nhất trong lưới, nên không DP (ε = ∞, bị chặn tại 16) chịu đủ k, còn ε = 8 chịu ít hơn. k ∈ {0; 0,02; 0,05; 0,1; 0,2; 0,4}, cùng đơn vị AUPRC. Ba dạng, giá trị c/k:

| dạng | ε = 0,5 | 1 | 2 | 4 | 8 | ∞ |
|---|---|---|---|---|---|---|
| tuyến tính | 0,031 | 0,062 | 0,125 | 0,250 | 0,500 | 1 |
| log | 0,143 | 0,245 | 0,388 | 0,568 | 0,776 | 1 |
| bão hoà (τ = 2) | 0,221 | 0,394 | 0,632 | 0,865 | 0,982 | 1 |

- α ∈ {1; 0,1} (E3 v2 không có α = 100), 25 cặp (ngân hàng, seed) mỗi α. Không train. Chạy lại `src/run_e6.py --baseline earlystop` cho kết quả trùng tuyệt đối các file `e6_*.csv` cũ (nay là `e6_*_earlystop.csv`).

### Không có chi phí riêng tư (k = 0)

Số cặp có U > 0 ở từng ε cố định (`results/e6_k0_by_eps.csv`), bằng đúng số cặp `gain_global` > 0 ở E3 v2. Trong ngoặc là mốc cũ (`e6_k0_by_eps_earlystop.csv`):

| α | ε = 0,5 | 1 | 2 | 4 | 8 | ∞ (không DP, 300 vòng) |
|---|---|---|---|---|---|---|
| 1 | 0 (1) | 1 (1) | 6 (10) | 10 (12) | 12 (14) | 20 (23) |
| 0,1 | 0 (1) | 1 (1) | 3 (6) | 5 (11) | 7 (15) | 20 (20) |

Cùng bảng với `gain_own` (test riêng; chỉ mô tả, `results/e6_k0_by_eps_own.csv`): 0 / 3 / 7 / 10 / 10 / 14 trên 25 cặp (α = 1) và 0 / 3 / 2 / 6 / 8 / 11 trên 25 (α = 0,1), cùng chiều với `gain_global` nhưng thấp hơn.

Ở α = 0,1, ε ≤ 2 là lợi ích đo **trong ngân sách 300 vòng** (các lần chạy đó chưa hội tụ, xem E3). Với mốc mới, không cặp nào được lợi ở ε = 0,5. Ở ε = 1, mỗi α có đúng một cặp được lợi:
- α = 1, seed 1, ngân hàng 4 (30 856 mẫu, 19 ca gian lận): MLP local 0,573, FL + DP 0,645, lợi ích +0,072;
- α = 0,1, seed 2, ngân hàng 1 (66 628 mẫu, 17 ca gian lận): MLP local 0,497, FL + DP 0,586, lợi ích +0,089.

Với mốc cũ, hai cặp được lợi ở ε ≤ 1 đều là ô MLP local sụp (α = 1 seed 0 ngân hàng 3; α = 0,1 seed 4 ngân hàng 0, lợi ích chỉ 1e-4). Hiện vật đó không còn.

### Chọn ε tốt nhất (`results/e6_best_choice.csv`)

Số cặp tham gia (trên 25), trong ngoặc là ε được chọn. Bảng cũ: `results/e6_best_choice_earlystop.csv` và mục [Trước/sau](#trướcsau-khi-đổi-mốc-local).

**α = 1**

| k | tuyến tính | log | bão hoà |
|---|---|---|---|
| 0 | 20 (∞) | 20 (∞) | 20 (∞) |
| 0,02 | 15 (∞) | 15 (∞) | 15 (∞) |
| 0,05 | 12 (∞) | 12 (∞) | 12 (∞) |
| 0,1 | 6 (1 × ε = 2, 3 × ε = 4, 2 × ∞) | 5 (1 × ε = 2, 4 × ∞) | 5 (∞) |
| 0,2 | 3 (ε = 2) | 2 (ε = 2) | 0 |
| 0,4 | 2 (ε = 2) | 0 | 0 |

**α = 0,1**

| k | tuyến tính | log | bão hoà |
|---|---|---|---|
| 0 | 20 (∞) | 20 (∞) | 20 (∞) |
| 0,02 | 15 (∞) | 15 (∞) | 15 (∞) |
| 0,05 | 11 (∞) | 11 (∞) | 11 (∞) |
| 0,1 | 4 (3 × ε = 4, 1 × ∞) | 4 (∞) | 4 (∞) |
| 0,2 | 4 (3 × ε = 2, 1 × ∞) | 3 (2 × ε = 2, 1 × ∞) | 2 (1 × ε = 2, 1 × ∞) |
| 0,4 | 3 (ε = 2) | 1 (ε = 2) | 0 |

Cách đọc:
- **k ≤ 0,05**: mọi dạng chi phí cho cùng kết quả, mọi ngân hàng tham gia đều chọn không DP. Lý do: mất AUPRC do DP (0,05 ở α = 1, 0,15 ở α = 0,1 khi đi từ không DP sang ε = 8, theo E3) lớn hơn chi phí riêng tư tiết kiệm được. Phần này không phụ thuộc mốc local.
- **k = 0,1**: chi phí riêng tư tối đa đã lớn hơn lợi ích trung vị của FL ở E2 (0,03–0,06 với mốc mới; cũ 0,08–0,11), nên chỉ 4–6/25 cặp còn tham gia (cũ 6–13). Chỉ dạng tuyến tính làm DP thường được chọn (ε = 4 rẻ hơn không DP 0,075). Với log hoặc bão hoà, ε = 4 chỉ rẻ hơn 0,01–0,04 nên hiếm khi bù được phần AUPRC mất. Ngoại lệ ở k = 0,1: 1 cặp chọn ε = 2 (α = 1, log); ở k ≥ 0,2 thêm 6 lựa chọn ε = 2 dưới log hoặc bão hoà (danh sách ở Tóm tắt E6 mục 3; từng cặp trong `results/e6_choice_pairs.csv`).
- **k ≥ 0,2**: gần như tất cả rút lui (0–4/25). Các cặp còn lại là ngân hàng có MLP local thấp (0,50–0,66) trong seed có mô hình FL + DP tốt (α = 0,1 seed 2 chiếm 3 cặp), không còn là ô sụp như mốc cũ.
- **So α**: với mốc cũ, α = 0,1 có nhiều cặp tham gia hơn α = 1 (13 so với 6–8 ở k = 0,1) vì MLP local cũ ở α = 0,1 rất yếu (0,547, kéo xuống bởi 4 ô sụp). Với mốc mới, MLP local ở α = 0,1 (0,685) chỉ thấp hơn α = 1 (0,716) một chút, còn DP làm mất nhiều hơn ở α = 0,1. Vì vậy ở k = 0,1 số tham gia là 4 (α = 0,1) so với 5–6 (α = 1). **Kết luận cũ "α = 0,1 có nhiều ngân hàng muốn tham gia hơn" không còn.**
- Hình [figures/e6_participation.pdf](../figures/e6_participation.pdf): tỉ lệ cặp có U > 0 ở từng ε cố định, mỗi đường một k, mỗi ô một (α, dạng chi phí). Với tuyến tính và k ≥ 0,1, đường có đỉnh ở giữa (ε = 2–4); với log và bão hoà, đường gần như luôn cao nhất ở ε = ∞. Hình với mốc cũ: `figures/e6_participation_earlystop.pdf`.

### Ngân hàng nào tham gia

Trong một seed, mọi ngân hàng được chấm cùng một mô hình FL trên cùng test toàn cục, nên `gain_global`(ε) = AUPRC_FL(ε) − AUPRC_local,i. Thứ hạng giữa các ngân hàng trong một seed vì vậy **không đổi theo ε**: ai tham gia chỉ phụ thuộc vào MLP local của ngân hàng đó tốt đến đâu. σ_i lớn của ngân hàng nhỏ (E3) chỉ ảnh hưởng qua AUPRC_FL chung. Tương quan hạng giữa `gain_global` (không DP, 300 vòng) và số ca gian lận trong train là −0,60 (α = 1) và −0,35 (α = 0,1); cũ −0,52 và −0,49. Ở ε = 8, số ca gian lận trung vị của cặp tham gia so với không tham gia là 31 so với 63 (α = 1; cũ 29,5 so với 64) và 15 so với 15,5 (α = 0,1; cũ 15 so với 76). Ở α = 0,1, khác biệt cũ về số ca gian lận giữa cặp tham gia và không tham gia biến mất khi đổi mốc.

## Trước/sau khi đổi mốc local

Mốc cũ: MLP local dừng sớm (patience 5, tối đa 30 epoch), có 5 ô sụp. Mốc mới: MLP local 100 epoch cố định, epoch cuối. ε, k, 3 dạng chi phí, `eps_cap` = 16 và quy tắc chia nhóm giữ nguyên. E5 (giá trị liên minh, Shapley, Gini) không đổi. Số cũ được tái tạo trùng tuyệt đối bằng `python src/run_e6.py --baseline earlystop`.

| chỉ số | α | cũ (dừng sớm) | mới (100 epoch) |
|---|---|---|---|
| MLP local trung bình (test toàn cục) | 1 / 0,1 | 0,674 / 0,547 | 0,716 / 0,685 |
| E2: số cặp `gain_global` > 0 (FedAvg 100 vòng) | 100 / 1 / 0,1 | 25 / 24 / 21 | 25 / 21 / 20 |
| E6 k = 0, không DP (300 vòng) | 1 / 0,1 | 23 / 20 | 20 / 20 |
| E6 k = 0, ε = 8 | 1 / 0,1 | 14 / 15 | 12 / 7 |
| E6 k = 0, ε = 2 | 1 / 0,1 | 10 / 6 | 6 / 3 |
| E6 k = 0, ε ≤ 1 (mỗi ε) | 1 / 0,1 | 1 / 1 (ô sụp) | 0–1 / 0–1 (không phải ô sụp) |
| E6 k = 0,05, chọn ε tốt nhất (cả 3 dạng) | 1 / 0,1 | 14 / 16 | 12 / 11 |
| E6 k = 0,1, tuyến tính / log / bão hoà | 1 | 8 / 6 / 6 | 6 / 5 / 5 |
| E6 k = 0,1, tuyến tính / log / bão hoà | 0,1 | 13 / 13 / 13 | 4 / 4 / 4 |
| E6 k = 0,2, tuyến tính / log / bão hoà | 1 | 7 / 2 / 1 | 3 / 2 / 0 |
| E6 k = 0,2, tuyến tính / log / bão hoà | 0,1 | 10 / 9 / 7 | 4 / 3 / 2 |
| E5: ρ(Shapley, `gain_global` E2) | 100 / 1 / 0,1 | −0,14 / −0,42 / +0,20 | −0,74 / −0,86 / −0,40 |
| E5: ρ(leave-one-out, `gain_global` E2) | 100 / 1 / 0,1 | +0,08 / +0,06 / +0,10 | −0,02 / −0,16 / −0,42 |
| E5: v({i}) − MLP local | 100 / 1 / 0,1 | +0,027 / +0,011 / +0,122 | −0,016 / −0,032 / −0,016 |
| ρ(`gain_global`, số ca gian lận train) | 1 / 0,1 | −0,52 / −0,49 | −0,60 / −0,35 |
| free-rider: số cặp free_rider / other / under_rewarded | 1 | 4 / 17 / 4 | 5 / 15 / 5 |
| free-rider: số cặp free_rider / other / under_rewarded | 0,1 | 5 / 17 / 3 | 6 / 14 / 5 |

Câu kết luận phải đổi: xem đầu báo cáo (Tóm tắt E5 mục 5, Tóm tắt E6 mục 1–6) và `docs/E6_FREE_RIDER_REPORT.md`. Bảng theo từng cặp (α, seed, ngân hàng), có đánh dấu 5 ô từng sụp: `results/e6_free_rider_old_new.csv`.

### Độ nhạy theo mốc local

`results/e6_baseline_sensitivity.csv` (`python scripts/e6_baseline_compare.py`, sau khi chạy `src/run_e6.py --baseline B` cho từng mốc B). Số cặp tham gia trên 25, chọn ε tốt nhất:

| mốc local | α | k = 0 (= không DP) | k = 0, ε = 8 | k = 0,05 | k = 0,1 tuyến tính / log / bão hoà | free_rider / other / under_rewarded | ρ(lợi ích, leave-one-out) |
|---|---|---|---|---|---|---|---|
| MLP 100 epoch (chính) | 1 | 20 | 12 | 12 | 6 / 5 / 5 | 5 / 15 / 5 | −0,16 |
| | 0,1 | 20 | 7 | 11 | 4 / 4 / 4 | 6 / 14 / 5 | −0,42 |
| MLP dừng sớm (cũ) | 1 | 23 | 14 | 14 | 8 / 6 / 6 | 4 / 17 / 4 | +0,06 |
| | 0,1 | 20 | 15 | 16 | 13 / 13 / 13 | 5 / 17 / 3 | +0,10 |
| MLP 300 epoch | 1 | 21 | 13 | 12 | 5 / 5 / 5 | 4 / 17 / 4 | +0,02 |
| | 0,1 | 21 | 9 | 14 | 9 / 9 / 9 | 5 / 15 / 5 | −0,22 |
| XGBoost local | 1 | 10 | 5 | 5 | 4 / 4 / 4 | 6 / 15 / 4 | −0,28 |
| | 0,1 | 15 | 7 | 9 | 8 / 8 / 8 | 2 / 19 / 4 | +0,20 |
| local chọn theo validation | 1 | 10 | 6 | 6 | 6 / 6 / 6 | 5 / 16 / 4 | −0,16 |
| | 0,1 | 15 | 5 | 7 | 4 / 4 / 4 | 3 / 17 / 5 | +0,02 |
| v({i}) của E5 | 1 | 22 | 15 | 15 | 11 / 9 / 9 | 4 / 19 / 2 | +0,12 |
| | 0,1 | 22 | 8 | 11 | 6 / 6 / 6 | 6 / 12 / 7 | −0,66 |

- Các kết luận **vững qua mọi mốc**: (a) ở k ≤ 0,05 không ai chọn DP; (b) ε = 8 có ít cặp được lợi hơn hẳn không DP; (c) nhóm under_rewarded không ai còn tham gia ở k = 0,1 (0/2 đến 0/7). Điểm (c) phần lớn đã nằm trong định nghĩa nhóm: under_rewarded là các cặp có lợi ích không DP **dưới trung vị** của seed, nên khi chi phí tăng chúng rút lui trước. Đây không phải phát hiện độc lập về động lực.
- DP vẫn được chọn dưới log hoặc bão hoà ở mọi mốc, nhưng chỉ khi k ≥ 0,1: 6–13 lựa chọn tuỳ mốc (`results/e6_choice_pairs_*.csv`).
- Các kết luận **phụ thuộc mốc**: mức tham gia tuyệt đối (10–23/25 khi không DP); dấu của ρ(lợi ích, đóng góp); đặc điểm nhóm free-rider (xem `E6_FREE_RIDER_REPORT.md`).
- ep300 là độ nhạy cho so sánh với FL 300 vòng (ε = ∞ và mọi ε của E6). Với ep300, số tham gia gần mốc chính ở α = 1 và cao hơn ở α = 0,1 (9 so với 4 ở k = 0,1). Theo quy ước, hai bản khác nhau thì dùng kết luận yếu hơn (mốc chính 100 epoch).
- XGBoost local và local chọn theo validation dùng val để dừng sớm hoặc để chọn, nên không cùng quy trình với FL (vòng cuối, không dùng val). Với hai mốc này, FedAvg không DP chỉ có lợi cho 10/25 cặp ở α = 1.

## Hình

- [figures/e5_shapley.pdf](../figures/e5_shapley.pdf): ô trái là v(S) theo |S| (mean ± std qua mọi liên minh và seed; không vẽ v(∅) ≈ 0,0017); ô phải là tỉ trọng Shapley so với tỉ trọng train, thang log, có đường chia đều (1/5) và đường chia theo kích thước. Không đổi khi đổi mốc local.
- [figures/e6_participation.pdf](../figures/e6_participation.pdf): tỉ lệ cặp (ngân hàng, seed) có U > 0 theo ε, mỗi đường một k (mốc MLP 100 epoch). Cùng hình với các mốc khác: `figures/e6_participation_{earlystop,ep300,xgb_local,local_best,e5_single}.pdf` (`local_best` = local chọn theo validation; tên mốc ghi trên đầu mỗi hình).
- [figures/e6_free_rider.pdf](../figures/e6_free_rider.pdf): tỉ lệ còn tham gia theo k của từng nhóm free-rider; các mốc khác: `figures/e6_free_rider_{…}.pdf`.

## Hạn chế

- **E5 không có DP.** Shapley với DP chưa tính: mỗi lần chạy DP 300 vòng mất 25–35 phút, nên 31 liên minh × 5 seed × 2 α là ngoài khả năng trước buổi báo cáo. E5 và E6 vì vậy chưa nối với nhau: E6 chưa có chuyển khoản theo Shapley (t_i trong `src/utility.py` vẫn dùng số giả).
- **Shapley không phải quy tắc chia thưởng.** 88–90 % Shapley là hạng tử "tự train" [v({i}) − v(∅)]/5, nên Shapley ở đây chủ yếu đo "một ngân hàng tự train đã đạt khoảng 0,7", không đo phần đóng góp cho hợp tác. Không trình bày Shapley như quy tắc chia thưởng đề xuất; phần thưởng theo đóng góp hợp tác thuần (đổi mốc v(∅) thành mức tự train) chưa chạy.
- **E6 đo lợi ích trên test toàn cục.** Trên test riêng của ngân hàng, khi không DP chỉ 14/25 (α = 1) và 11/25 (α = 0,1) cặp được lợi (`results/e6_k0_by_eps_own.csv`), so với 20/25 và 20/25 trên test toàn cục; test riêng có rất ít ca gian lận nên số này nhiễu. Quyết định tham gia trong E6 vì vậy dựa trên lợi ích trên phân phối chung, chưa phải trên dữ liệu của chính ngân hàng.
- **Mốc "tự train" của E5 và E2/E6 gần nhau nhưng chưa trùng.** E5 dùng v({i}) = FedAvg một ngân hàng, 100 vòng; E2 và E6 dùng MLP local 100 epoch (từ 23/12/2026). MLP local cao hơn v({i}) 0,016 / 0,032 / 0,016 (α = 100 / 1 / 0,1); ở α = 1 độ lệch vượt ngưỡng đối chiếu 0,02 đặt trước. Chẩn đoán reset Adam mỗi epoch cho thấy khác biệt phù hợp với trạng thái bộ tối ưu. Quy tắc 100 epoch được chọn sau khi phát hiện lỗi dừng sớm và sau khi đã có số E5 (xem `LIMITATIONS.md`). Với mốc cũ (dừng sớm), hai mốc lệch 0,12 ở α = 0,1 và thứ hạng ngược chiều.
- **E5 dùng cấu hình E1 (100 vòng), E6 dùng E3 v2 (300 vòng).** Mốc không DP của E6 là off 300 vòng (20/25 và 20/25 cặp được lợi), hơi khác E2 (21/25 và 20/25).
- **AUPRC không cộng được.** Tổng v({i}) qua 5 ngân hàng là 3,35–3,64, gấp hơn 4 lần v(N). Không có cách chia v(N) nào cho mỗi ngân hàng ít nhất v({i}), tức lõi (core) của trò chơi rỗng. Phần thưởng của 3 quy tắc nên đọc là **tỉ trọng tương đối**, không phải khoản bù cho ngân hàng.
- **`bank_id` không phải cùng một ngân hàng qua các seed** (mỗi seed chia Dirichlet lại). `results/e6_bank_gain_mean.csv` lấy trung bình theo `bank_id` qua seed, nên các dòng của nó **không** mô tả một ngân hàng cụ thể; không dùng file này trong bài. Muốn mô tả theo ngân hàng thì nhóm theo đặc điểm (số mẫu, số ca gian lận), như mục "Ngân hàng nào tham gia".
- **c(ε) và k là giả định mô hình**, không đo từ dữ liệu. Mốc chuẩn hoá `eps_cap` = 16 cũng là một lựa chọn: nó quyết định chi phí của không DP so với ε = 8. Kết luận ở mục 3 của Tóm tắt E6 phụ thuộc trực tiếp vào lựa chọn này.
- **E6 là quyết định "vào liên minh 5 ngân hàng hay không"**, với mọi ngân hàng cùng ε. Không mô phỏng việc một ngân hàng rời đi làm liên minh và mô hình thay đổi (cần train lại), không tìm cân bằng, và không cho mỗi ngân hàng một ε riêng (dù `target_epsilon` đã hỗ trợ list).
- 5 seed: mọi số đếm và tương quan hạng chỉ để mô tả. Các cặp (ngân hàng, seed) trong cùng seed dùng chung một mô hình nên không độc lập; không tính CI trên 25 cặp.
- Test toàn cục chỉ có 95 ca gian lận và cố định cho mọi seed (xem LIMITATIONS.md).

## Tái tạo

```
$env:PYTHONIOENCODING = "utf-8"
python src/run_e5.py --smoke
python src/run_e5.py --jobs 5
python src/run_e6.py --smoke
python src/run_e6.py
python src/run_e6.py --baseline earlystop
python src/run_e6.py --baseline ep300
python src/run_e6.py --baseline xgb_local
python src/run_e6.py --baseline local_best
python src/run_e6.py --baseline e5_single
python scripts/report_e5_e6.py --baseline earlystop
python scripts/report_e5_e6.py
python scripts/e6_baseline_compare.py
python scripts/e5_appendix.py
```

- Mốc local: `src/run_e6.py` mặc định dùng `baseline: ep100` trong `configs/e6.yaml` (đọc `results/e3_v2_bank_gain.csv`). `--baseline B` đọc `results/e3_v2_bank_gain_{B}.csv` (B = earlystop, ep300, xgb_local, local_best, e5_single; các file này do `src/report_e3.py` ghi trên nhánh `fix/local-baseline`) và ghi `results/e6_*_{B}.csv`, `figures/e6_*_{B}.*`. `scripts/report_e5_e6.py --baseline earlystop` ghi `e6_k0_by_eps_earlystop.csv`; bản mặc định ghi thêm `results/e5_gain_correlation.csv`. `scripts/e6_baseline_compare.py` ghi `results/e6_free_rider_old_new.csv` và `results/e6_baseline_sensitivity.csv`.

- `src/run_e5.py` đọc `configs/e5.yaml` (kế thừa `e1.yaml`), train 480 liên minh rồi ghi `results/e5_coalitions.csv`, `e5_bank_info.csv`, `e5_shapley.csv`, `e5_rules.csv`, `e5_summary.csv`. Liên minh đã xong được bỏ qua khi chạy lại; `--parts shapley rules` tính lại từ CSV, không train. Thời gian theo HANDOFF: khoảng 15 phút cho mỗi α với 5 tiến trình.
- `src/run_e6.py` đọc `configs/e6.yaml` và `results/e3_v2_bank_gain.csv`, ghi `results/e6_participation.csv`, `e6_best_choice.csv`, `e6_bank_gain_mean.csv`, các file free-rider (`e6_free_rider.csv`, `e6_free_rider_groups.csv`, `e6_free_rider_pairs.csv`) và `figures/e6_participation.*`, `figures/e6_free_rider.*`. Không train, vài giây.
- `scripts/report_e5_e6.py` (mới) chỉ đọc CSV. Nó kiểm tra lại Shapley, v(N) so với E1 và số cặp k = 0 so với E3 v2, in mọi bảng phụ ở trên, rồi ghi `results/e5_decomposition.csv`, `e5_surplus.csv`, `e5_value_by_size.csv`, `e6_k0_by_eps.csv` và `figures/e5_shapley.*`.
- `scripts/e5_appendix.py` đọc `results/e5_coalitions.csv` (không train), kiểm chứng người chơi vô dụng và sai số Shapley Monte Carlo rồi ghi `results/e5_appendix_dummy.csv`, `results/e5_appendix_montecarlo.csv`.