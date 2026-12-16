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
| `local_auprc_global` | AUPRC của MLP local-only của ngân hàng đó trên test toàn cục |
| `gain_own` | Như `gain_global` nhưng chấm trên test riêng của ngân hàng. NaN khi test đó không có gian lận |
| `gain_own_ci_low`, `gain_own_ci_high` | CI 95% của `gain_own`, bootstrap cặp (cùng mẫu lấy lại cho cả hai mô hình), phân tầng theo nhãn, 1000 lần |
| `fedavg_auprc_own`, `local_auprc_own` | Hai thành phần của `gain_own` |
| `fedavg_run_id`, `local_run_id` | Nối với `results/e1_runs.csv` và `e1_per_bank.csv` |

Mọi số AUPRC lấy từ kết quả E1. `run_e2.py` chạy lại FedAvg và MLP local để có dự đoán cho phần CI, và dừng nếu số chạy lại lệch khỏi E1 quá 1e-9. Ngân hàng không có gian lận trong train có MLP local trả điểm hằng, nên `local_auprc_global` bằng tỉ lệ gian lận (khoảng 0,0017).

## Chưa có

- **DP trong Shapley:** chưa dùng. Cấu hình DP chưa chốt: E3 v1 chỉ là tạm thời, đang chờ E3 v2 (xem mục dưới).
- **`src/utility.py`:** vẫn dùng số giả, chưa nối với kết quả thật.

## Kết quả E3 cần cho E5–E6

> **TẠM THỜI (E3 v1), sẽ thay bằng E3 v2.** v1 chưa hội tụ ở vòng 100; v2 tinh chỉnh lại số vòng, lr và C trên 3 seed tinh chỉnh. **Chưa dùng cấu hình và các số dưới đây cho Shapley.** Mục này sẽ được cập nhật khi v2 xong.

Chi tiết: [docs/E3_REPORT.md](E3_REPORT.md). Cấu hình DP của v1: `dp_mode: dp`, `dp: true`, `max_grad_norm: 1`, `lr: 0.001`, `batch_size: 512`, `delta: 1.0e-6`, `target_epsilon` là một số hoặc list dài K (mỗi ngân hàng một ε). 100 vòng, `min20`.

**ε nhỏ nhất mà FedAvg + DP vẫn hơn MLP local trung bình** (hiệu cặp theo seed, CI 95% t, 5 seed, `results/e3_v1_vs_local.csv`):

| α | ε nhỏ nhất có hiệu trung bình > 0 | Hiệu tại đó | CI 95% | ε nhỏ nhất có CI > 0 |
|---|---|---|---|---|
| 1 | 8 | +0,005 | [−0,068; +0,079] | không có (chỉ off và clip-only) |
| 0,1 | không có (ε = 8: −0,024) | – | – | không có (chỉ off và clip-only) |

Tức là với cấu hình này, **không có ε hữu hạn nào trong {8, 4, 2, 1, 0,5} mà FL + DP hơn MLP local một cách có ý nghĩa**. Ở α = 1, ε = 8 chỉ hoà. Không có DP (off: +0,109 ở α = 1, +0,194 ở α = 0,1) hoặc chỉ cắt gradient (clip-only: +0,101, +0,169) thì FL vẫn hơn rõ ở 5/5 seed. Nếu E6 cần một vùng ε mà tham gia còn có lợi, vùng đó nằm ở ε ≥ 8 (chưa chạy ε > 8).

**Ngân hàng nhỏ cần σ lớn hơn nhiều với cùng ε.** σ_i ≈ tỉ lệ với n_i^(−1/2) (hình `figures/e3_v1_sigma_vs_n.pdf`). Ở ε = 4: σ = 1,0 với n = 147 873, nhưng σ = 9,5 với n = 976 (α = 0,1). Cột `noise_multiplier` và `n_train` trong `results/e3_v1_per_bank.csv` cho σ_i của từng ngân hàng ở từng lần chạy. Hệ quả cho động lực tham gia: với cùng ε, ngân hàng nhỏ đóng góp bản cập nhật nhiễu hơn (và FedAvg cân theo n_i nên ảnh hưởng của họ nhỏ), đồng thời ngân hàng tệ nhất có AUPRC trên test riêng giảm mạnh nhất (0,66 → 0,44 ở α = 1, 0,44 → 0,10 ở α = 0,1, từ off đến ε = 4). Nếu E6 cho mỗi ngân hàng chọn ε riêng, ε của ngân hàng nhỏ sẽ quyết định nhiều nhất đến chất lượng bản cập nhật của chính họ.

**Cẩn thận khi dùng v(S) có DP:** nhiều lần chạy DP chưa hội tụ ở vòng 100 (AUPRC ≈ 0,001 trong 50+ vòng đầu ở ε nhỏ). Một liên minh nhỏ có ngân hàng nhỏ sẽ có σ lớn, nên v(S) có thể bằng ≈ 0 chỉ vì chưa thoát pha đầu.

Các hạn chế khác nằm trong [LIMITATIONS.md](../LIMITATIONS.md).
