# Phần LaTeX của bài: hình, bảng, E5 và E6

Các file ở đây ghép thẳng vào khung PETS 2027 của nhóm (`pets2027-khung.zip`), cùng tên thư mục. Hình và bảng sinh từ `results/`, không train lại, không sửa tay:

```
$env:PYTHONIOENCODING = "utf-8"
python scripts/paper_figures.py     # vẽ lại mọi hình
python scripts/export_tables.py     # xuất lại mọi bảng
python -m pytest -q tests/test_paper_export.py tests/test_paper_text.py
```

## Có gì

| Thư mục | Là gì |
|---|---|
| `sections/` | Chữ của phần E5–E6 và mục "Kiểm chứng bổ sung", kèm hình và bảng của chúng |
| `references-bo-sung.bib` | Hai tài liệu mới (`carlini2022`, `bahnsen2013`); chép vào `references.bib` của khung. Nếu khung đã có thì đổi khoá cho khớp |
| `floats/` | Khối hình và bảng (chú thích, nhãn, mô tả) cho các mục khác; chữ của các mục đó do Chóc viết |
| `tables/` | Mỗi file một `tabular`, không có khung và chú thích |
| `figures/` | `.pdf` để đưa vào bài, `.png` để xem nhanh. Rộng đúng một cột (3,337 inch) hoặc hai cột (7,006 inch) |

## Ghép vào khung

1. Chép `sections/`, `floats/`, `tables/`, `figures/*.pdf` vào khung. `05b-dong-luc.tex`, `06e-e5.tex`, `06f-e6.tex`, `06g-free-rider.tex` thay file trống cùng tên.
2. Cuối `sections/11-phu-luc.tex`, thêm `\input{floats/11-phu-luc}`, `\input{sections/11a-phu-luc-e5-e6}` và `\input{sections/11b-phu-luc-bo-sung}`. Thêm `\input{sections/06i-bo-sung}` sau mục Sparkov (`06h`).
3. Ở mỗi mục dưới đây, thêm một dòng ngay sau tiêu đề mục:

| File của khung | Thêm dòng | Trong bản Word |
|---|---|---|
| `sections/03-problem-setup.tex` | `\input{floats/03-phan-chia}` | Hình 11a |
| `sections/06b-e1-e2.tex` | `\input{floats/06b-e1-e2}` | Bảng 1, Hình 4 |
| `sections/06c-e3.tex` | `\input{floats/06c-e3}` | Bảng 2 và 3 (gộp), Hình 1 |
| `sections/06d-e4.tex` | `\input{floats/06d-e4}` | Hình 7 (phần đầu) |
| `sections/06h-sparkov.tex` | `\input{floats/06h-sparkov}` | Bảng 7, Hình 9 |

Hình 5 (phần Shapley) nằm trong `06e-e5.tex`; Hình 6, Bảng 5 và bảng vòng lặp tham gia nằm trong `06f-e6.tex`.

**Thân bài và phụ lục.** Thân bài tối đa 12 trang, nên chỉ giữ hình và bảng chính. Ở phụ lục: Hình 2, 3, 5 (phần kích thước liên minh), 7 (phần sau), 8, 10, 11b–d, 12 và Bảng 4, 6, 8. Muốn đưa hình hay bảng nào lên thân bài thì chuyển nguyên khối `figure` hoặc `table` của nó sang file mục tương ứng; số hình tự cập nhật. Câu nhắc tới từng hình, bảng: phần 5 của `docs/MANUSCRIPT_FIXES.md`.

Cần có trong khung: lệnh `\eps` (`lenh.tex`), gói `icomma` (`tiengviet.tex`), các khoá `jia2019`, `ghorbani2019`, `liu2022`, `yuan2024` (`references.bib`).

## Số trong bài

`tests/test_paper_text.py` tính lại mọi con số trong `sections/` từ `results/` rồi tìm đúng cụm chữ trong bài. Sửa câu có số thì sửa cụm tương ứng trong file test. Số cũ và số mới của bản Word: `docs/MANUSCRIPT_FIXES.md`.

| Bảng | Hình | Nội dung | File trong `results/` |
|---|---|---|---|
| | `partition_*` | Phân chia dữ liệu, hạt giống 0 | `partition_bank_stats` |
| `e1_auprc` | `e1_auprc`, `e2_convergence` | AUPRC: tập trung, FedAvg, tự train | `e1_runs`, `e1_local_ep100_runs`, `e1_local_best_runs`, `e2_runs`, `e3_v2_runs`; hình: `e1_summary`, `e2_convergence_table` |
| `e2_gain` | `e2_bank_gain` | Lợi ích của FL không DP so với tự train | `fl_vs_local`; hình: `e2_bank_gain` |
| `e2_mu` | | Chọn μ của FedProx | `e2_fedprox_mu_sweep`, `e1_history` |
| `e3_dp`, `e3_xgb` | `e3_eps_auprc`, `e3_sigma` | FedAvg với DP-SGD theo ε, so với MLP và XGBoost tự train | `e3_v2_summary`, `e3_v2_vs_local`, `e3_v2_vs_local_xgb_local`; hình: `e3_v2_bank_gain`, `e3_v2_per_bank` |
| `e4_mia` | `e4_mia`, `e4_tradeoff`, `e4_roc_fraud` | Tấn công suy đoán thành viên | `e4_mia_summary`; hình: `e4_tradeoff`, `e4_mia`, `e4_mia_roc` |
| `e5_shapley`, `e5_value_by_size` | `e5_shapley`, `e5_value_by_size` | Giá trị liên minh, ba quy tắc chia, Gini | `e5_surplus`, `e5_summary`, `e5_decomposition`, `e5_value_by_size`; hình: `e5_rules`, `e5_value_by_size` |
| `e6_cost` | | Ba dạng chi phí riêng tư | công thức trong `src/privacy_cost.py` |
| `e6_participation`, `e6_baseline` | `e6_participation` | Số cặp muốn tham gia | `e6_best_choice`, `e6_baseline_sensitivity`; hình: `e6_participation` |
| `e6_loop` | `e6_loop` | Vòng lặp tham gia | `e6_loop_summary` |
| `e6_free_rider` | `e6_free_rider` | Ba nhóm ngân hàng | `e6_free_rider_groups`, `e6_free_rider` |
| `ext_ten_seeds`, `ext_canary`, `ext_lira`, `ext_dp_v3`, `ext_fedxgb`, `ext_cost` | | Kiểm chứng bổ sung: 10 hạt giống, tấn công mạnh hơn, DP v3, XGBoost liên kết, chi phí | `ext_fl_vs_local`, `ext_canary_attacks_summary`, `ext3_dp_lira_summary`, `ext3_dp_compare`, `ext2_fedxgb_compare`, `cost_compare` |
| `sparkov_auprc`, `sparkov_gain`, `sparkov_dp` | `sparkov_eps_auprc`, `sparkov_clip` | Bộ dữ liệu thứ hai | `e1_sparkov_*`, `fl_vs_local`, `e3_sparkov_summary`, `e3_sparkov_vs_local`, `e3_sparkov_vs_local_xgb_local`; hình: `*_collapse`, `*_history`, `dataset2_eps_auprc` |

**Kiểm chứng bổ sung (29/12).** Mục `06i` thêm khoảng nửa đến một trang vào thân bài, nên phải đo lại giới hạn 12 trang sau khi ghép. Nếu quá dài, chuyển hai đoạn cuối (XGBoost liên kết, chi phí) xuống phụ lục và giữ một câu ở thân bài. Các câu ở tóm tắt, mục 6.1–6.2 và mục E4 còn nói "5 hạt giống", "chưa hơn XGBoost tự train" hoặc "không phát hiện được rò rỉ" phải nhắc tới Mục `sec:ext`. Phần này chưa được biên dịch thử, vì máy viết không có LaTeX.
