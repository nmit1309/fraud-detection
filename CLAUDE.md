# CLAUDE.md

## Bối cảnh
- Bài báo: học liên kết (FL) chống gian lận liên ngân hàng, có differential privacy (DP). Dữ liệu ULB `creditcard.csv`, chia Dirichlet cho 5 ngân hàng (α = 100 / 1 / 0,1).
- Tác giả (tên trong bài): Nguyễn Phương Vy (= Vóc), Lê Anh Minh (= Chóc), Nguyễn Thiện Hùng (= Hùng); đơn vị: Trường Công nghệ và Khoa học Ứng dụng (College of Technology and Applied Sciences), Trường Đại học Ngoại thương (Foreign Trade University), Hà Nội. Tài liệu nội bộ vẫn dùng tên gọi tắt.
- Nhóm: Chóc viết bài; Vóc làm thực nghiệm; Hùng làm Shapley và động lực tham gia (E5–E6). Hùng dùng `run_federated` theo [docs/HANDOFF_HUNG.md](docs/HANDOFF_HUNG.md).
- Lịch (ngày thứ N trong lịch = 07/12/2026 + (N−1) ngày):
  - E3: XONG 16/12/2026 (v2)
  - E4: XONG 17/12/2026
  - E1 và E3 trên dataset thứ hai (Sparkov): XONG 18/12/2026
  - E6, vòng lặp tham gia: XONG 28/12/2026
  - Cả bài, gồm bản LaTeX (mẫu PETS 2027): 31/12/2026
  - Khoá mã (tag v1.0): 03/01/2027
- Hạn gần nhất: 31/12/2026 cho cả bài. Ưu tiên kết quả chắc chắn, đúng quy trình, hơn là làm thêm thí nghiệm mới.

## Quy ước đã chốt
- Test toàn cục cố định: `split_seed=2026`, lưu ở `data/global_test_idx.npy`. Không ghi đè file này; nếu tính lại ra khác thì code sẽ dừng.
- `min20` là bản chính; `pure` để ở phụ lục.
- Seed 0–4. Riêng so sánh không DP trên ULB (FedAvg, FedProx, XGBoost liên kết với các mốc local) dùng 10 seed 0–9; luôn báo kèm phân tích chỉ trên seed mới 5–9. Seed 97–99 chỉ để tinh chỉnh.
- Luôn báo cáo mô hình ở VÒNG CUỐI. `best_round` và `val_auprc` chỉ để tham khảo.
- Tiền xử lý không phụ thuộc dữ liệu (`preprocessing: fixed`).
- `bank_id` đánh số 0–4 ở mọi nơi.
- MLP tập trung lấy bản dừng sớm làm bản chính (`results/legacy/central_mlp_earlystop_e1_runs.csv`); bản 100 epoch để ở phụ lục.
- Mốc MLP local (từ 23/12/2026): bản chính là **100 epoch cố định, lấy epoch cuối, không dùng val** (`src/local_baseline.py`, `MAIN = "ep100"`) ở mọi nơi (E2, E3, E6, Sparkov); 300 epoch là độ nhạy; dừng sớm (mốc cũ, 5 ô sụp) chỉ ở phụ lục. Nếu ep100 và ep300 cho kết luận khác nhau thì báo cả hai và dùng kết luận yếu hơn. LIMITATIONS ghi rõ quy tắc này được chọn SAU khi thấy lỗi dừng sớm và số E5, không viết là chọn mù.
- Bảng chính của E1/E2/E3 luôn có XGBoost local. Mốc chọn MLP ep100 hoặc XGBoost theo val của chính ngân hàng gọi là **"local chọn theo validation"** (không dùng "local tốt nhất": ở ULB nó kém XGBoost local ở α = 100 và 1); mã `local_best` trong tên file, cột, run_id giữ nguyên.
- Kết luận chính (câu chữ sửa 29/12/2026 theo kết quả 10 seed, **chờ nhóm chốt**):
  - ULB, không DP: FedAvg hơn MLP local cùng kiến trúc ở cả ba α; hơn XGBoost local ở α = 100 và 0,1, chưa ở α = 1.
  - Luôn nêu kèm hai điểm yếu: riêng seed 5–9 chưa đủ để kết luận FedAvg hơn XGBoost local, và Sparkov không lặp lại lợi thế này.
  - Có DP: không ε hữu hạn nào hơn mô hình local có ý nghĩa thống kê.
  - So với XGBoost local luôn báo hiệu, CI, p gốc và p Holm (qua 3 α). Không viết "dữ liệu càng lệch thì FL càng có ích".
- Câu chữ về rò rỉ và DP: không viết "mô hình không rò rỉ" (LiRA phát hiện rò rỉ khi không DP); không viết DP bảo vệ giao dịch gian lận trước máy chủ; không viết "v3 tốt hơn v2". Khi nói DP làm giảm LiRA, nêu rằng hai bên khác cả số vòng lẫn bộ tối ưu.
- Cấu hình DP chính là **v2** (E3, E4, E6, vòng lặp, canary, chi phí). **v3** chỉ là phân tích bổ sung.
- `docs/EXT_PROTOCOL*.md` đã chốt, không sửa; điểm lệch ghi trong `docs/EXT_REPORT.md`. File đó sinh bằng `scripts/make_ext_report.py`, không sửa tay.
- Chỉ số chính là AUPRC trên test toàn cục. AUPRC theo ngân hàng là số phụ, luôn đi kèm CI bootstrap.
- Engine chính là `loop`; `flower` phải cho kết quả trùng (có test).
- Giữ nguyên schema CSV trong `src/records.py`. Dữ liệu thêm thì ghi vào file riêng, như `e2_drift.csv`.
- Khoá config mới phải nằm trong `config.OPTIONAL` để run_id cũ không đổi.
- Quy ước viết bài: với 5 seed thì viết "không phát hiện được lợi ích có ý nghĩa thống kê", KHÔNG viết "không có lợi ích". Số chính khi trình bày lợi ích là số cặp (ngân hàng, seed) có `gain_global` > 0.
- Chi phí DP ở α = 0,1 và ε ≤ 2 phải ghi là đo "trong ngân sách 300 vòng", vì các lần chạy đó chưa hội tụ.
- Máy Windows/PowerShell: lệnh gợi ý cho người dùng không được dùng `&&`.
- Chạy script trên Windows: đặt `$env:PYTHONIOENCODING = "utf-8"` trước, nếu không thì `print` có chữ tiếng Việt sẽ lỗi `UnicodeEncodeError` (cp1252).
- Mỗi thí nghiệm có `configs/eN.yaml` (có thể dùng `inherit: e1.yaml`) và `src/run_eN.py` (có `--smoke`, `--jobs`). Luôn chạy `--smoke` trước khi chạy thật. `python -m pytest -q` phải đạt.

## Quy tắc git
- Mỗi việc một nhánh, tách từ `master`; merge qua PR, không merge thẳng.
- Không push vào nhánh của người khác.
- Commit kết quả trong `results/`. Không commit `checkpoints/`.

## Trạng thái (29/12/2026)
- **Bộ nộp (29/12/2026), nhánh `feat/submission-en`:** chốt nộp bản LaTeX. Bài tiếng Anh ở `paper_en/` (mẫu PoPETs 2027, thân bài 9/12 trang), sinh bảng và hình bằng `scripts/export_paper_en.py`, không sửa tay; arXiv bắt buộc có bản tiếng Anh. `README.md` là bản tiếng Anh, bản tiếng Việt ở `README.vi.md`. `website/`, `poster/`, `release/` (thẻ HuggingFace; dựng dữ liệu và trọng số bằng `scripts/build_hf_release.py`). Test: `tests/test_paper_en.py`. Chỗ nhóm phải điền: tìm `TODO` và `[AUTHORS:`.
- **Thí nghiệm bổ sung A–J: XONG 29/12/2026**, trên nhánh `feat/limitations-ext` (đã gồm master tới PR 14), vào master qua PR. Quy tắc ghi trước khi chạy: `docs/EXT_PROTOCOL.md`, `_2`, `_3`, `_4`. Mọi số: [docs/EXT_REPORT.md](docs/EXT_REPORT.md).
  - 10 seed, ULB (α = 100 / 1 / 0,1): FedAvg − MLP local +0,062 / +0,055 / +0,048, p Holm < 0,001 / < 0,001 / 0,023; FedAvg − XGBoost local +0,022 / +0,024 / +0,080, p Holm 0,026 / 0,091 / 0,012. Chỉ seed 5–9: so với XGBoost local không α nào có ý nghĩa.
  - FedProx: mu chọn lại trên seed 97–99, vẫn 0,01. ULB, 10 seed: hơn XGBoost local ở cả ba α (seed 5–9 cũng vậy), hơn FedAvg ở α = 1 (+0,031, p Holm 0,028). Sparkov: không hơn XGBoost local.
  - Rò rỉ (ULB, α = 1): LiRA khi không DP có AUC 0,590 (gian lận) và 0,519 (hợp lệ). Ở ε = 8 (v3), nhóm gian lận: mô hình cuối 0,590 → 0,531 (p Holm 0,002); máy chủ + LiRA 0,578 → 0,577 (p Holm 0,825). Canary (v2): DP giảm AUC với tấn công trên mô hình toàn cục, chưa có ý nghĩa với máy chủ (p Holm 0,052).
  - DP v3 (q = 0,1, 100 vòng, SGD lr = 1, C = 3): không ô nào hơn v2 hay MLP local có ý nghĩa; kém XGBoost local có ý nghĩa ở α = 1 với cả ba ε (8, 4, 2).
  - XGBoost liên kết (không có DP) hơn FedAvg ở mọi α trên cả hai bộ (+0,038 đến +0,355).
  - Chi phí nghiệp vụ, kiểm định chính: ULB không so sánh nào có ý nghĩa; Sparkov: FedAvg tốn hơn XGBoost local ở α = 100 và 0,1.
- **Bản thảo:** bản Word sửa bằng Track Changes, nhật ký ở [docs/MANUSCRIPT_CHANGES.md](docs/MANUSCRIPT_CHANGES.md) (`*.goc.docx` là bản trước khi sửa). `paper/` thêm `06i-bo-sung`, `11b-phu-luc-bo-sung` và 6 bảng `ext_*`; **chưa biên dịch LaTeX**, phải đo lại giới hạn 12 trang.
- **Đổi mốc local (23–24/12/2026), đã vào master 27/12/2026** (PR 12 và 13): mốc ep100, ep300, local chọn theo validation; báo cáo E2/E3/Sparkov/E5–E6 và LIMITATIONS theo mốc mới; mọi số cho bài: `docs/MANUSCRIPT_NUMBERS.md`.
- **E6, vòng lặp tham gia (28/12/2026):** `src/run_e6_loop.py`, `configs/e6_loop.yaml`. Ngân hàng hết lợi (U ≤ 0) thì rời cùng lúc, liên minh còn lại train lại, lặp tới khi ổn định. Không DP: hỏi một lần đếm thừa, và từ k = 0,1 liên minh tan rã ở cả ba α. Có DP (300 vòng, cấu hình E3 v2): ở α = 0,1 tan rã ở cả 5 seed với mọi ε hữu hạn, kể cả khi k = 0 (nên không phụ thuộc dạng c(ε) được giả định); ở α = 1, k = 0 còn 9/25 (ε = 8) và 4/25 (ε = 4) so với 12/25 khi không DP, và tan rã khi ε ≤ 2 hoặc k ≥ 0,05. Phân tích bổ sung với v3 (30/12/2026; ε = 8, 4, 2): ở α = 0,1, k = 0 cũng tan rã ở 28/30 cặp (seed, ε): 15/15 ở seed 0–4, 13/15 ở seed 5–9; báo cáo [docs/E6_LOOP_V3_REPORT.md](docs/E6_LOOP_V3_REPORT.md), đã vào master 30/12/2026 (PR 16). Chi tiết: [docs/E6_LOOP_REPORT.md](docs/E6_LOOP_REPORT.md).
- **Phần LaTeX của Hùng (28/12/2026):** hình, bảng và chữ của E5–E6 cho khung PETS 2027 nằm trong `paper/`, sinh bằng `scripts/paper_figures.py` và `scripts/export_tables.py`; cách ghép: [paper/README.md](paper/README.md). Số cũ và số mới của bản Word: [docs/MANUSCRIPT_FIXES.md](docs/MANUSCRIPT_FIXES.md).
- Số 5 seed theo mốc mới (phần không DP đã được thay bằng số 10 seed ở trên khi viết kết luận; ULB min20, α = 100 / 1 / 0,1): FedAvg − MLP local 100 epoch +0,062 / +0,066 / +0,056 (CI > 0 / > 0 / chứa 0; `gain_global` > 0: 25 / 21 / 20 trên 25); FedAvg − XGBoost local +0,027 / +0,028 / +0,074, p Holm 0,20 / 0,24 / 0,13. E3 v2: không ε hữu hạn nào hơn MLP local; α = 1: ε = 8 hoà (+0,002), ε = 2 kém có ý nghĩa với ep100 (p Holm 0,025) nhưng không với ep300. Sparkov FedAvg 300 vòng − XGBoost local: +0,015 / −0,058 / −0,235, p Holm 0,52 / 0,52 / 0,145.
- **E1–E4 và dataset 2 (Sparkov: E1 + E3 rút gọn) đã xong**; nhánh `feat/dataset2` merge vào master bằng merge cục bộ (`git merge --no-ff`, cùng ngoại lệ vì không có gh).
- **Việc còn lại theo lịch:** nộp cả bài 31/12/2026 (bản LaTeX tiếng Anh `paper_en/`; ba ghi chú đỏ ở `sections/z-mandatory.tex` đã điền 30/12/2026 theo câu trả lời của nhóm, `main.pdf` đã dựng lại; bản arXiv: `scripts/build_arxiv.py`); khoá mã (tag v1.0) 03/01/2027.
- Dataset 2 (chi tiết: [docs/DATASET2_REPORT.md](docs/DATASET2_REPORT.md)):
  - Sparkov 300 000 dòng, đặc trưng cố định 23 cột, `min_legit` = 5 000 (tỉ lệ gian lận lớn nhất một ngân hàng ở α = 0,1: 18,9 %), MLP baseline trần 100 epoch; khoá `dataset`, `global_test`, `min_legit` nằm trong `config.OPTIONAL` (run_id ULB không đổi).
  - Lặp lại trên Sparkov: (a) FedAvg (off 300 vòng) hơn MLP local ở α = 100 và 1 (25/25 và 23/25 cặp `gain_global` > 0; α = 0,1 chưa có ý nghĩa thống kê); (b) với ε hữu hạn không phát hiện được lợi ích của FL + DP so với local (hướng lặp lại; mức độ không so được vì cấu hình DP lấy nguyên từ ULB, ε = 8 chỉ đạt 0,26 ở α = 1); (c) chi phí do nhiễu, không do cắt.
  - Giới hạn: Sparkov học chậm (FedAvg 300 vòng vẫn thấp hơn MLP tập trung 0,035 ở α = 100), FedAvg ở α = 0,1 rất bất ổn theo seed; rò rỉ theo thẻ nhỏ (XGBoost −0,004 AUPRC). E3 Sparkov phải chạy `--jobs 6` (12 tiến trình DP hết RAM).
- E4 (MIA) đã vào master: `feat/e4-mia` merge bằng merge cục bộ `6dba5a4` (`git merge --no-ff`, cùng ngoại lệ vì không có gh); pytest 47/47 đạt trên nhánh và trên master. Kết quả: tấn công dựa trên loss không phát hiện được rò rỉ thành viên có ý nghĩa thống kê (chỉ đúng cho tấn công này; LiRA thì có, xem phần A–J); không có vi phạm cận DP (Clopper–Pearson 95 %). Chi tiết: [docs/E4_REPORT.md](docs/E4_REPORT.md).
- DP/E3 đã vào master: `feat/dp-opacus` merge bằng merge cục bộ `5060d11` (`git merge --no-ff`, NGOẠI LỆ với quy tắc PR vì máy không có gh; được người dùng cho phép). Trước đó đã merge origin/master (`eb3142e`, `src/privacy_cost.py` của Hùng) vào nhánh; pytest 40/40 đạt trên nhánh và trên master.
- E1 và E2 đã vào master: merge `1cf5910` (PR #4, `feat/e2-fedprox` → master). E1 vào nhánh E2 qua merge `57796f2`; PR #3 (`feat/e1-fixed-test`) đã đóng, không merge. Các commit E2: `fcb8eb8` (A), `3dbf037` (B), `5d607fd` (C).
- Kết quả E2 (min20; mốc cũ dừng sớm, thay bằng số ở mục Trạng thái): FedAvg hơn MLP local 0,10–0,19 AUPRC ở mọi α. FedProx (mu = 0,01) cao hơn FedAvg +0,024 ở α = 1 và +0,030 ở α = 0,1, nhưng mức tăng nhỏ hơn std của hiệu theo seed. Tổng hợp đều (uniform) tại α = 0,1 thắng FedAvg ở 5/5 seed, nhưng ở pure lại làm seed 3 tệ đi, nên giả thuyết "bị lấn át" chỉ đúng một phần. Chi tiết: [docs/E2_REPORT.md](docs/E2_REPORT.md).

## Việc tiếp theo: Opacus/DP-SGD và E3
- DP-1 xong (nhánh `feat/dp-opacus`): `src/dp.py`, `fed.local_train_dp`, `tests/test_dp.py`, `src/check_dp.py`. `dp_mode` ∈ {off, clip_only, dp} nằm trong `OPTIONAL`; khoá `dp` cũ = (dp_mode == "dp"), ghi cả hai mà mâu thuẫn thì báo lỗi (e1.yaml có `dp: false`, nên bật DP phải đặt cả `dp: true`). `noise_multiplier` null thì tính từ `target_epsilon`. DP chỉ cài cho `fedavg` (FedProx + DP báo lỗi).
- Accountant RDP mỗi ngân hàng nằm trong `run_federated` (cấp simulation), client chỉ báo số bước, nên dùng chung cho cả `loop` và `flower`. File theo ngân hàng có thêm cột `dp_mode`, `target_epsilon`, `noise_multiplier`, `sample_rate`, `dp_steps`.
- E3 v1 (tạm thời, đã đổi tên thành `results/e3_v1_*`, `figures/e3_v1_*`, `checkpoints/e3_v1/`, `configs/e3_v1.yaml`): C = 1, lr = 1e-3, batch 512, 100 vòng, δ = 1e-6 (tinh chỉnh dùng 1e-5). Chưa hội tụ ở vòng 100, nên làm E3 v2: chọn (vòng ∈ {100, 300}, lr, C ∈ {1, 3}) ở ε = 2, α = 1, theo val vòng cuối trung bình qua seed tinh chỉnh {97, 98, 99}; config `configs/e3.yaml` (`name: e3_v2`). Chi tiết: [docs/E3_REPORT.md](docs/E3_REPORT.md).
- Phát hiện E3 v1: nhiều lần chạy DP chưa hội tụ ở vòng 100 (AUPRC đứng ~0,001 suốt 50+ vòng); 18/70 lần chạy sụp; 83–100 % gradient của mẫu gian lận bị cắt ở C = 1 (vòng 100, có nhiễu).
- Quyết định E3 (16/12/2026):
  - KHÔNG thêm `pos_weight` cho DP: dưới cắt gradient theo từng mẫu, mẫu gian lận đã bị cắt về C nên trọng số không còn tác dụng. (Ở v2, C = 3, vòng 1 chỉ 53–82 % mẫu gian lận bị cắt nên lập luận yếu hơn; vẫn giữ, ghi trong LIMITATIONS.md.)
  - (v1) C = 3 chỉ ở phụ lục độ nhạy. Không đổi cấu hình chính v1 sang C = 3 vì nó tốt hơn trên test (đó là chọn sau khi nhìn test). Ở v2, C = 3 được chọn lại bởi quy tắc định trước trên val (seed 97–99), nên hợp lệ.
  - Batch 2048 loại vì không khả thi ở α = 0,1 (n_i < 2048), không phải vì kết quả.
  - E3 v2: tinh chỉnh lại có quy tắc vì đường train chưa hội tụ (chẩn đoán trên quá trình train, không phải trên test). **XONG 16/12/2026** (80/80 lần chạy, off E1 trùng E1 lệch 0,0); v2 là bản chính, v1 là phụ lục trong `docs/E3_REPORT.md`.
  - Số liệu DP trong `docs/HANDOFF_HUNG.md` đã thay bằng v2 (hết tạm thời).
  - Kết quả v2 (min20, AUPRC toàn cục): α = 1: off300 0,766, clip 0,756, ε 8/4/2/1/0,5 = 0,719/0,701/0,683/0,535/0,092; α = 0,1: off300 0,741, clip 0,722, ε 8/4/2/1/0,5 = 0,594/0,515/0,217/0,118/0,001. Sụp 12/80. Không có ε hữu hạn nào hơn MLP local có ý nghĩa. Với mốc cũ (dừng sớm) hiệu trung bình > 0 từ ε = 2 (α = 1) và ε = 8 (α = 0,1), ≤ 15/25 cặp; với mốc ep100: chỉ ε = 8 ở α = 1 (+0,002), ≤ 12/25 (α = 1) và ≤ 7/25 (α = 0,1) cặp, không DP 20–21/25. E2 và E3 cùng mốc MLP local (E1, test toàn cục); E3 thêm CI t qua seed (4 bậc tự do), không tính CI trên 25 cặp (không độc lập). Hội tụ (vòng 250 → 300): α = 1 ε = 8, 4 đi ngang; ε ≤ 2 và mọi ε ở α = 0,1 còn tăng.
  - Mọi phân tích trong báo cáo phải chạy lại được từ repo (`scripts/`).
- δ: v1 lệch (δ = 1e-5 khi tinh chỉnh, 1e-6 ở lưới chính; sai lệch đã ghi nhận) vì config v1 có hai khoá `dp.delta` và `dp.tune_delta`. Đã sửa: `run_e3.config_delta` chỉ đọc `dp.delta`, cấm `tune_delta`, và kiểm tra δ của mọi lần chạy DP (`tests/test_e3_delta.py`). Chốt 16/12/2026: **δ = 1e-6 cho MỌI lần chạy DP của v2** (tinh chỉnh và lưới chính; chặt hơn 1e-5 và thoả δ < 1/N với N là toàn bộ dữ liệu). **Từ nay δ = 1e-6 là quy ước cho E4 và E6.** Giữ assert `delta < 1/n_i`.
- Off và clip-only không có đảm bảo DP (ε = ∞), nên không ghi δ: cột `delta` để trống; `eps_actual_max` = inf ở clip-only, trống ở off. Kiểm tra δ chỉ áp cho dòng `dp_mode == "dp"`.
- **Cấu hình E3 v2 (đã chọn):** 300 vòng, C = 3, lr = 1e-3, batch 512, δ = 1e-6; chọn theo AUPRC val gộp ở vòng cuối trung bình trên seed tinh chỉnh 97–99 (ε = 2, α = 1, min20): val 0,754 ± 0,056; ô thứ hai 300 vòng, C = 1: 0,740 ± 0,045 (`results/e3_v2_tuning.csv`). C = 3 ở v2 là do quy tắc tinh chỉnh trên seed tách riêng chọn, khác v1 (C = 3 chỉ là phụ lục độ nhạy).
- Epsilon cấu hình riêng cho từng ngân hàng (E6 cần).
- PrivacyEngine/accountant phải cộng dồn qua mọi vòng, KHÔNG reset mỗi vòng.
- Dùng Poisson sampling, DP mức mẫu. Epsilon toàn hệ = max_i epsilon_i (parallel composition).
- Epsilon = ∞ chạy HAI baseline: no-DP và clip-only.
- Tinh chỉnh DP chỉ trên val vòng cuối, seed tinh chỉnh tách khỏi 0–4 (v1: ε = 4, seed 99; v2: ε = 2, seed 97–99), rồi giữ cố định. Ghi phần tinh chỉnh này vào `LIMITATIONS.md`.
- Lưu checkpoint mô hình cuối cho E4 vào `checkpoints/` (không commit).

## Điểm còn mở
- E3 v1: số vòng (100) chưa tinh chỉnh cho DP (v2 xử lý); C = 3 tốt hơn C = 1 khoảng 0,02–0,06 ở α = 1 trên test (chỉ ở phụ lục).
- Sparkov chưa có E5, LiRA và canary; XGBoost liên kết chưa có DP.
- Đã xử lý 29/12/2026: ý nghĩa thống kê của FedProx (10 seed) và việc chọn mu trên seed 0 (chọn lại trên seed 97–99).
