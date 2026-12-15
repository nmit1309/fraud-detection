# CLAUDE.md

## Bối cảnh
- Bài báo: học liên kết (FL) chống gian lận liên ngân hàng, có differential privacy (DP). Dữ liệu ULB `creditcard.csv`, chia Dirichlet cho 5 ngân hàng (α = 100 / 1 / 0,1).
- Nhóm: Chóc viết bài; Vóc làm thực nghiệm; Hùng làm Shapley và động lực tham gia (E5–E6). Hùng dùng `run_federated` theo [docs/HANDOFF_HUNG.md](docs/HANDOFF_HUNG.md).
- Lịch (ngày thứ N trong lịch = 07/12/2026 + (N−1) ngày):
  - E3 phần 1 (ε = ∞, 8, 4): 24/12/2026
  - E3 phần 2 (ε = 2, 1, 0.5): 25/12/2026
  - Đường cong ε–AUPRC: 26/12/2026
  - E4: 28–30/12/2026
  - Khoá mã (tag v1.0): 03/01/2027

## Quy ước đã chốt
- Test toàn cục cố định: `split_seed=2026`, lưu ở `data/global_test_idx.npy`. Không ghi đè file này; nếu tính lại ra khác thì code sẽ dừng.
- `min20` là bản chính; `pure` để ở phụ lục.
- Seed 0–4.
- Luôn báo cáo mô hình ở VÒNG CUỐI. `best_round` và `val_auprc` chỉ để tham khảo.
- Tiền xử lý không phụ thuộc dữ liệu (`preprocessing: fixed`).
- `bank_id` đánh số 0–4 ở mọi nơi.
- MLP tập trung lấy bản dừng sớm làm bản chính (`results/legacy/central_mlp_earlystop_e1_runs.csv`); bản 100 epoch để ở phụ lục.
- Chỉ số chính là AUPRC trên test toàn cục. AUPRC theo ngân hàng là số phụ, luôn đi kèm CI bootstrap.
- Engine chính là `loop`; `flower` phải cho kết quả trùng (có test).
- Giữ nguyên schema CSV trong `src/records.py`. Dữ liệu thêm thì ghi vào file riêng, như `e2_drift.csv`.
- Khoá config mới phải nằm trong `config.OPTIONAL` để run_id cũ không đổi.
- Máy Windows/PowerShell: lệnh gợi ý cho người dùng không được dùng `&&`.
- Chạy script trên Windows: đặt `$env:PYTHONIOENCODING = "utf-8"` trước, nếu không thì `print` có chữ tiếng Việt sẽ lỗi `UnicodeEncodeError` (cp1252).
- Mỗi thí nghiệm có `configs/eN.yaml` (có thể dùng `inherit: e1.yaml`) và `src/run_eN.py` (có `--smoke`, `--jobs`). Luôn chạy `--smoke` trước khi chạy thật. `python -m pytest -q` phải đạt.

## Quy tắc git
- Mỗi việc một nhánh, tách từ `master`; merge qua PR, không merge thẳng.
- Không push vào nhánh của người khác.
- Commit kết quả trong `results/`. Không commit `checkpoints/`.

## Trạng thái (15/12/2026)
- E1 và E2 đã vào master: merge `1cf5910` (PR #4, `feat/e2-fedprox` → master). E1 vào nhánh E2 qua merge `57796f2`; PR #3 (`feat/e1-fixed-test`) đã đóng, không merge. Các commit E2: `fcb8eb8` (A), `3dbf037` (B), `5d607fd` (C).
- Kết quả E2 (min20): FedAvg hơn MLP local 0,10–0,19 AUPRC ở mọi α. FedProx (mu = 0,01) cao hơn FedAvg +0,024 ở α = 1 và +0,030 ở α = 0,1, nhưng mức tăng nhỏ hơn std của hiệu theo seed. Tổng hợp đều (uniform) tại α = 0,1 thắng FedAvg ở 5/5 seed, nhưng ở pure lại làm seed 3 tệ đi, nên giả thuyết "bị lấn át" chỉ đúng một phần. Chi tiết: [docs/E2_REPORT.md](docs/E2_REPORT.md).

## Việc tiếp theo: Opacus/DP-SGD và E3
- DP-1 xong (nhánh `feat/dp-opacus`): `src/dp.py`, `fed.local_train_dp`, `tests/test_dp.py`, `src/check_dp.py`. `dp_mode` ∈ {off, clip_only, dp} nằm trong `OPTIONAL`; khoá `dp` cũ = (dp_mode == "dp"), ghi cả hai mà mâu thuẫn thì báo lỗi (e1.yaml có `dp: false`, nên bật DP phải đặt cả `dp: true`). `noise_multiplier` null thì tính từ `target_epsilon`. DP chỉ cài cho `fedavg` (FedProx + DP báo lỗi).
- Accountant RDP mỗi ngân hàng nằm trong `run_federated` (cấp simulation), client chỉ báo số bước, nên dùng chung cho cả `loop` và `flower`. File theo ngân hàng có thêm cột `dp_mode`, `target_epsilon`, `noise_multiplier`, `sample_rate`, `dp_steps`.
- E3 xong trên `feat/dp-opacus` (chưa merge): C = 1, lr = 1e-3, batch 512 (batch 2048 loại vì q > 1 ở α = 0,1), δ = 1e-6. FedAvg + DP không hơn MLP local có ý nghĩa ở ε hữu hạn nào; α = 1 hoà ở ε = 8; 18/70 lần chạy sụp (ε ≤ 2). Nhiều lần chạy DP chưa hội tụ ở vòng 100. Chi tiết: [docs/E3_REPORT.md](docs/E3_REPORT.md). Checkpoint: `checkpoints/e3/`, `checkpoints/e3_sens/`.
- `delta = 1e-6` (đổi từ 1e-5 ngày 15/12/2026, vì ở α = 0,1 có ngân hàng n_i > 100 000), và phải assert `delta < 1/n_i` cho từng ngân hàng. Phần tinh chỉnh E3 đã chạy với 1e-5.
- Epsilon cấu hình riêng cho từng ngân hàng (E6 cần).
- PrivacyEngine/accountant phải cộng dồn qua mọi vòng, KHÔNG reset mỗi vòng.
- Dùng Poisson sampling, DP mức mẫu. Epsilon toàn hệ = max_i epsilon_i (parallel composition).
- Epsilon = ∞ chạy HAI baseline: no-DP và clip-only.
- Chọn C (clip) và lr trên val tại epsilon = 4, seed 0, rồi giữ cố định. Ghi phần tinh chỉnh này vào `LIMITATIONS.md`.
- Lưu checkpoint mô hình cuối cho E4 vào `checkpoints/` (không commit).

## Điểm còn mở
- E3: số vòng (100) chưa tinh chỉnh cho DP; loss không có `pos_weight`; C = 3 tốt hơn C = 1 khoảng 0,02–0,06 ở α = 1 (phụ lục).
- FedProx chưa có ý nghĩa thống kê (p ≈ 0,2).
- mu được chọn trên seed 0, mà seed 0 cũng nằm trong tập seed đánh giá.
