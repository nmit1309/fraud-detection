# Bàn giao cho Hùng: gọi lõi FL để tính Shapley

Lõi FL là `run_federated(config) -> dict` trong `src/fed.py`. Hàm `train_federated(client_ids, config)` **chưa có**: chữ ký còn chờ nhóm chốt với bạn, sau đó nó chỉ là một lớp bọc mỏng quanh `run_federated`. Hàm `train_federated(banks, alpha, ...)` cũ đã bị thay thế.

## Ba điều cần nhớ

1. **Phân vùng chính là `min20`.** `pure` chỉ để đối chiếu trong phụ lục.
2. **Giá trị liên minh v(S) là AUPRC trên test toàn cục ở vòng cuối:** `result["row"]["final_round_auprc"]`. Không dùng `val_auprc`, vì đó là giá trị ở vòng tốt nhất trên val.
3. **Không dùng AUPRC theo ngân hàng cho Shapley.** Nhiều ngân hàng chỉ có 3 ca gian lận trong test, nên số này quá nhiễu.

## Cách gọi

Cài đặt: `pip install -r requirements.txt`, đặt `creditcard.csv/creditcard.csv` ở gốc repo, rồi chạy từ gốc repo:

```python
import sys
sys.path.insert(0, "src")
from config import load_config
from fed import run_federated

cfg = load_config("configs/e1.yaml", smoke=True)["run"]   # smoke=True: 2 vòng; bỏ đi để chạy đủ 100 vòng
cfg.update(alpha=1.0, variant="min20", seed=0, client_ids=[0, 2])
result = run_federated(cfg)
print(result["row"]["final_round_auprc"])                 # 0.6536 ở chế độ smoke
```

**FedProx:** thêm `cfg.update(strategy="fedprox", mu=0.01)` (mu đã chọn ở E2 nằm trong `results/e2_fedprox_mu_sweep.csv`, cột `selected`). `strategy="fedavg"` phải đi với `mu=0`, nếu không sẽ báo lỗi. Với `mu=0`, FedProx cho kết quả trùng FedAvg (có test).

`load_config(...)["run"]` đã có mọi siêu tham số. Bạn chỉ cần thêm `alpha` (100, 1 hoặc 0.1), `variant`, `seed` (0–4) và `client_ids`. Thiếu khoá hoặc gõ sai tên khoá sẽ báo lỗi.

## `client_ids`

| Giá trị | Ý nghĩa |
|---|---|
| `None` | Cả 5 ngân hàng |
| `[0, 2]` | Chỉ ngân hàng 0 và 2 train. Id từ 0 đến 4, thứ tự không quan trọng |
| `[]` | Liên minh rỗng: không train, trả điểm hằng. AUPRC bằng tỉ lệ gian lận của test, khoảng 0,0017. Dùng làm v(∅) |

Với cùng `alpha`, `variant`, `seed`, mọi tập con dùng chung phép chia dữ liệu, khởi tạo mô hình và test toàn cục, nên so sánh trực tiếp được. Val gộp luôn lấy từ cả 5 ngân hàng, kể cả ngân hàng không tham gia. Nó ảnh hưởng ngưỡng, F1, precision, recall, `val_auprc` và `best_round`; không ảnh hưởng `final_round_auprc`.

## Kết quả trả về

| Khoá | Nội dung |
|---|---|
| `row` | Một dòng theo schema CSV: `auprc` (bằng `final_round_auprc`), `roc_auc`, `f1`, `precision`, `recall`, `threshold`, `val_auprc`, `best_round`, `client_ids`, `run_id`, cấu hình |
| `per_bank` | Danh sách 5 dòng, kể cả ngân hàng không tham gia: `bank_id`, `n_train`, `n_fraud_train`, `n_fraud_test`, `auprc`, `ci_low`, `ci_high`, `eps_actual`. AUPRC là NaN nếu test không có gian lận |
| `history` | AUPRC val và test toàn cục theo từng vòng, từ vòng 0 (chưa train). Rỗng khi `client_ids=[]` |
| `state` | `state_dict` của MLP ở vòng cuối |
| `config` | Config đã dùng, `client_ids` đã sắp xếp |

`run_federated` không ghi file. Muốn ghi CSV thì dùng `upsert` trong `src/records.py`. Mỗi tập con có `run_id` riêng.

## Chạy đủ 32 tập con

Lưu thành file rồi chạy từ gốc repo. Thêm `--smoke` để thử nhanh.

```python
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

sys.path.insert(0, "src")  # chạy từ gốc repo
from config import load_config
from fed import run_federated


def value(args):
    subset, alpha, seed, smoke = args
    cfg = load_config("configs/e1.yaml", smoke=smoke)["run"]
    cfg.update(alpha=alpha, variant="min20", seed=seed, client_ids=list(subset), n_bootstrap=1)
    return subset, seed, run_federated(cfg)["row"]["final_round_auprc"]


if __name__ == "__main__":  # bắt buộc trên Windows
    smoke = "--smoke" in sys.argv
    subsets = [c for k in range(6) for c in combinations(range(5), k)]  # 32 tập con
    jobs = [(s, 1.0, seed, smoke) for seed in range(5) for s in subsets]
    start = time.time()
    with ProcessPoolExecutor(5) as ex:
        v = {(s, seed): x for s, seed, x in ex.map(value, jobs)}
    print(len(v), "lần chạy,", round(time.time() - start), "giây")
```

`v[(subset, seed)]` là giá trị liên minh. `shapley(players, v)` trong `src/shapley.py` cần một hàm nhận `frozenset`, ví dụ cho một seed: `shapley(range(5), lambda S: v[(tuple(sorted(S)), seed)])`. Ở đây `n_bootstrap=1` để bỏ qua phần tính khoảng tin cậy theo ngân hàng, thứ Shapley không cần.

## Chi phí

Đo trên máy 16 nhân, chỉ dùng CPU, engine `loop`, `min20`. Thời gian tăng theo tổng số mẫu train của liên minh và dao động mạnh khi máy bận.

| Lần chạy | Thời gian |
|---|---|
| `[0, 2]`, smoke (2 vòng) | 1–6 giây |
| `[]` | 1–2 giây |
| `[3]` (ngân hàng nhỏ), 100 vòng | 7–12 giây |
| `[0, 2]`, 100 vòng | 23–41 giây |
| Cả 5 ngân hàng, 100 vòng | 21–79 giây |
| **32 tập con × 1 seed**, smoke, 5 tiến trình | 10 giây |
| **32 tập con × 1 seed**, 100 vòng, 5 tiến trình | **173 giây** (alpha=1) |

Suy ra Shapley chính xác cho 32 tập con × 5 seed = 160 lần chạy mất **khoảng 15 phút cho mỗi alpha**, khoảng 45 phút cho cả 3 alpha. Nếu máy bận thì nên tính gấp đôi. Mỗi tiến trình nạp riêng toàn bộ dữ liệu, nên hãy giảm số tiến trình nếu thiếu RAM.

## Lợi ích theo ngân hàng U_i: `results/e2_bank_gain.csv`

Sinh bởi `python src/run_e2.py --parts gain`. Mỗi dòng là một (`alpha`, `variant`, `seed`, `bank_id`): 3 alpha × 2 variant × 5 seed × 5 ngân hàng = 150 dòng. Lấy `variant == "min20"` cho bản chính.

**Dùng `gain_global` làm U_i.** `gain_own` chỉ để tham khảo: test riêng của nhiều ngân hàng chỉ có vài ca gian lận (có khi 0 ca, khi đó là NaN), nên khoảng tin cậy của nó rất rộng.

| Cột | Ý nghĩa |
|---|---|
| `alpha`, `variant`, `seed` | Ô thí nghiệm, giống E1 |
| `bank_id` | Ngân hàng 0–4. **Không** phải cùng một ngân hàng qua các seed: mỗi seed chia Dirichlet lại từ đầu |
| `n_train`, `n_fraud_train`, `n_fraud_test` | Cỡ train, số ca gian lận trong train và trong test riêng của ngân hàng |
| **`gain_global`** | **Chỉ số chính.** Bằng `fedavg_auprc_global − local_auprc_global` |
| `fedavg_auprc_global` | AUPRC của FedAvg (cả 5 ngân hàng, vòng cuối) trên test toàn cục. Giống nhau cho cả 5 ngân hàng của cùng một seed |
| `local_auprc_global` | AUPRC của MLP local-only của ngân hàng đó trên test toàn cục. **Từ 23/12/2026 là MLP local 100 epoch cố định** (`results/e1_local_ep100_runs.csv`); bản dừng sớm cũ ở `results/e2_bank_gain_earlystop.csv` |
| `gain_own` | Như `gain_global` nhưng chấm trên test riêng của ngân hàng. NaN khi test đó không có gian lận |
| `gain_own_ci_low`, `gain_own_ci_high` | CI 95% của `gain_own`, bootstrap cặp (cùng mẫu lấy lại cho cả hai mô hình), phân tầng theo nhãn, 1000 lần |
| `fedavg_auprc_own`, `local_auprc_own` | Hai thành phần của `gain_own` |
| `fedavg_run_id`, `local_run_id` | `fedavg_run_id` nối với `results/e1_runs.csv` / `e1_per_bank.csv`; `local_run_id` nối với `results/e1_local_ep100_runs.csv` / `e1_local_ep100_per_bank.csv` |

Mọi số AUPRC lấy từ kết quả E1 (FedAvg) và từ MLP local 100 epoch. `run_e2.py` chạy lại FedAvg và MLP local để có dự đoán cho phần CI, và dừng nếu số chạy lại lệch khỏi file kết quả quá 1e-9. Ngân hàng không có gian lận trong train có MLP local trả điểm hằng, nên `local_auprc_global` bằng tỉ lệ gian lận (khoảng 0,0017).

## Chưa có

- **DP trong Shapley:** chưa dùng. Cấu hình DP đã chốt theo E3 v2 (xem mục dưới).
- **`src/utility.py`:** đã xoá (27/12/2026). Đó là bản nháp dùng số giả, không file nào gọi tới; U_i thật nằm trong `src/run_e6.py`.

## Kết quả E3 cần cho E5–E6

Số liệu dưới đây là của **E3 v2** (bản chính, 16/12/2026). Chi tiết và bảng v1 để đối chiếu: [docs/E3_REPORT.md](E3_REPORT.md).

**Cấu hình DP (v2):** `dp_mode: dp`, `dp: true`, `max_grad_norm: 3`, `lr: 0.001`, `batch_size: 512`, `rounds: 300`, `delta: 1.0e-6`, `target_epsilon` là một số hoặc list dài K (mỗi ngân hàng một ε), `min20`. Cấu hình này được chọn trên val vòng cuối, trung bình qua seed tinh chỉnh 97–99, ở ε = 2, α = 1. δ = 1e-6 là quy ước chung cho E4 và E6. Mốc không DP cùng cấu hình là FedAvg 300 vòng, lr = 1e-3 (`off_same_cfg` trong `results/e3_v2_summary.csv`). Mốc FedAvg E1 vẫn là 100 vòng. Off và clip-only không có đảm bảo DP (ε = ∞), nên không ghi δ.

**Chi phí:** một lần chạy DP 300 vòng mất khoảng 25–35 phút (4,6–7 giây/vòng khi chạy song song 12 job). Không có DP thì khoảng 0,6 giây/vòng. Tính Shapley chính xác với 5 ngân hàng cần 31 liên minh × số seed, nên cần lên kế hoạch thời gian.

**AUPRC test toàn cục, vòng cuối** (mean ± std qua 5 seed; `results/e3_v2_summary.csv`):

| α | off 300 vòng | clip-only | ε = 8 | ε = 4 | ε = 2 | ε = 1 | ε = 0,5 |
|---|---|---|---|---|---|---|---|
| 1 | 0,766 ± 0,012 | 0,756 ± 0,022 | 0,719 ± 0,012 | 0,701 ± 0,014 | 0,683 ± 0,012 | 0,535 ± 0,130 | 0,092 ± 0,183 (2/5 sụp) |
| 0,1 | 0,741 ± 0,036 | 0,722 ± 0,043 | 0,594 ± 0,188 | 0,515 ± 0,266 | 0,217 ± 0,305 (1/5 sụp) | 0,118 ± 0,262 (4/5 sụp) | 0,001 (5/5 sụp) |

**ε nhỏ nhất mà FedAvg + DP vẫn hơn MLP local trung bình** (`results/e3_v2_vs_local.csv`). **Mốc đã đổi ngày 23/12/2026: MLP local 100 epoch cố định** (trước đó là MLP local dừng sớm của E1, có 5 ô sụp; số cũ ở `results/e3_v2_vs_local_earlystop.csv`). Mốc đo trên test toàn cục, giống `gain_global` của E2. "Hiệu" là hiệu cặp theo seed so với trung bình 5 ngân hàng, kèm CI 95 % t (5 seed, 4 bậc tự do). Hiệu này bằng trung bình của 25 giá trị `gain_global`. Cột "`gain_global` > 0" đếm số cặp (ngân hàng, seed) được lợi, như E2; số từng cặp nằm trong `results/e3_v2_bank_gain.csv`.

| α | ε nhỏ nhất có hiệu trung bình > 0 | Hiệu tại đó | CI 95% | Số seed thắng | `gain_global` > 0 | ε nhỏ nhất có CI > 0 |
|---|---|---|---|---|---|---|
| 1 | 8 | +0,002 | [−0,016; +0,020] | 3/5 | 12/25 | không có |
| 0,1 | không có | – | – | – | ≤ 7/25 | không có |

Số ngân hàng được lợi (`gain_global` > 0 trên 25 cặp) theo mức riêng tư:
- α = 1: off 300 vòng 20, clip-only 18, ε = 8 là 12, ε = 4 là 10, ε = 2 là 6, ε = 1 là 1, ε = 0,5 là 0.
- α = 0,1: off 300 vòng 20, clip-only 14, ε = 8 là 7, ε = 4 là 5, ε = 2 là 3, ε = 1 là 1, ε = 0,5 là 0.
- Đối chiếu E2 (FedAvg E1, không DP): 21/25 ở α = 1 và 20/25 ở α = 0,1.

Kết luận: **không có ε hữu hạn nào trong {8, 4, 2, 1, 0,5} mà FL + DP hơn MLP local một cách có ý nghĩa**. Ở α = 1, ε = 8 hoà (+0,002), ε = 4 là −0,015 [−0,032; +0,002], ε = 2 kém có ý nghĩa (−0,034 [−0,056; −0,012], p Holm 0,025; với MLP local 300 epoch thì chưa có ý nghĩa, p Holm 0,080). Ở α = 0,1 mọi ε hữu hạn có hiệu trung bình âm. Không có DP: off 300 vòng cho +0,049 [+0,029; +0,069] ở α = 1 và +0,056 [−0,011; +0,123] ở α = 0,1. So với XGBoost local, ngay cả off 300 vòng cũng chưa hơn có ý nghĩa (+0,012 ở α = 1, +0,074 ở α = 0,1, CI chứa 0). Nếu E6 cần một vùng ε mà tham gia còn có lợi kỳ vọng, chỉ còn ε = 8 ở α = 1, và lợi ích đó gần 0.

**Ngân hàng nhỏ cần σ lớn hơn nhiều với cùng ε.** σ_i ≈ tỉ lệ với n_i^(−1/2) (hình `figures/e3_v2_sigma_vs_n.pdf`). Với 300 vòng, σ lớn hơn v1 ở cùng ε. Ví dụ ở ε = 4: σ = 1,47 với n = 147 873, nhưng σ = 16,4 với n = 976 (α = 0,1); ở α = 1, σ đi từ 1,81 (n = 89 212) đến 9,73 (n = 2 855). Cột `noise_multiplier` và `n_train` trong `results/e3_v2_per_bank.csv` cho σ_i của từng ngân hàng ở từng lần chạy. Ngân hàng tệ nhất có AUPRC trên test riêng giảm mạnh nhất: 0,61 → 0,46 ở α = 1 và 0,38 → 0,13 ở α = 0,1, từ off 300 vòng đến ε = 4. Nếu E6 cho mỗi ngân hàng chọn ε riêng, ε của ngân hàng nhỏ sẽ ảnh hưởng nhiều nhất đến chất lượng bản cập nhật của chính họ.

**Cẩn thận khi dùng v(S) có DP:** các lần chạy DP vẫn đi qua một pha đầu AUPRC ≈ 0,001. Pha này dài khoảng 20 vòng ở ε = 8 và 140 vòng ở ε = 1 (α = 1), và dài hơn ở α = 0,1. So vòng 250 với vòng 300 (`results/e3_v2_plateau.csv`): ở α = 1, ε = 8 và 4 đã đi ngang, ε = 2 còn tăng nhẹ (+0,01), còn ε = 1 và 0,5 vẫn tăng; ở α = 0,1, mọi ε từ 8 đến 1 vẫn tăng. Một liên minh nhỏ có ngân hàng nhỏ có σ lớn, nên v(S) có thể ≈ 0 chỉ vì chưa thoát pha đầu trong 300 vòng.

Các hạn chế khác nằm trong [LIMITATIONS.md](../LIMITATIONS.md).
